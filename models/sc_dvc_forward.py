import math
import re
from typing import Mapping, Optional, Sequence, Union

import torch
from torch import nn
import torch.nn.functional as F

from models.sc_dvc import (
    ConditionedMultiScaleFusion,
    ConditionReasoningQueries,
    DualTrackQueryBank,
    FOCUS_TO_ID,
    GRANULARITY_TO_ID,
    GranularityEvidenceRefiner,
    PromptFiLM,
    PromptModulation,
    TemporalRelevancePredictor,
    TemporalTopologyGenerator,
    asymmetric_attention_mask,
    reweight_with_temporal_prior,
    scale_reasoning_offsets,
)


def _inverse_sigmoid(value: torch.Tensor) -> torch.Tensor:
    value = value.clamp(1e-5, 1.0 - 1e-5)
    return torch.log(value / (1.0 - value))


def _ids(value, mapping, batch_size: int, device: torch.device) -> torch.Tensor:
    if isinstance(value, str):
        items = [value] * batch_size
    elif torch.is_tensor(value):
        items = value.to(device=device, dtype=torch.long).reshape(-1)
        if items.numel() == 1:
            items = items.expand(batch_size)
        if items.numel() != batch_size:
            raise ValueError("Control batch size does not match video features.")
        return items
    else:
        items = list(value)
        if len(items) == 1 and batch_size > 1:
            items *= batch_size
        if len(items) != batch_size:
            raise ValueError("Control batch size does not match video features.")
    try:
        return torch.tensor([mapping[item.lower()] for item in items], device=device)
    except (AttributeError, KeyError) as error:
        raise ValueError(f"Unsupported control value: {error}") from error


def _temporal_references(valid_masks: Sequence[torch.Tensor]) -> torch.Tensor:
    references = []
    for mask in valid_masks:
        position = mask.cumsum(dim=1).to(torch.float32) - 0.5
        position = position / mask.sum(dim=1, keepdim=True).clamp_min(1)
        references.append(position.clamp(0.0, 1.0))
    return torch.cat(references, dim=1)


class TemporalPositionEmbedding(nn.Module):
    def __init__(self, dim: int, max_duration: int = 256):
        super().__init__()
        if dim % 2:
            raise ValueError("The hidden dimension must be even.")
        self.num_pos_feats = dim // 2
        self.max_duration = max_duration
        self.duration_proj = nn.Linear(max_duration, max_duration)

    def forward(self, valid_mask: torch.Tensor, durations: torch.Tensor) -> torch.Tensor:
        valid = valid_mask.to(torch.float32)
        position = valid.cumsum(dim=1)
        position = (position - 0.5) / valid.sum(dim=1, keepdim=True).clamp_min(1)
        position = position * (2.0 * math.pi)
        dim_t = torch.arange(self.num_pos_feats, device=valid.device, dtype=torch.float32)
        dim_t = 10000 ** (2 * (dim_t // 2) / self.num_pos_feats)
        position = position.unsqueeze(-1) / dim_t
        position = torch.stack((position[..., 0::2].sin(), position[..., 1::2].cos()), dim=-1)
        position = position.flatten(2)

        duration_steps = durations.to(device=valid.device).long().clamp(0, self.max_duration)
        duration_mask = torch.arange(self.max_duration, device=valid.device)[None] < duration_steps[:, None]
        duration_embedding = self.duration_proj(duration_mask.to(torch.float32))
        duration_embedding = duration_embedding[:, None].expand(-1, valid.shape[1], -1)
        return torch.cat((position, duration_embedding), dim=-1)


class TemporalFeaturePyramid(nn.Module):
    def __init__(self, dim: int, levels: int = 4, groups: int = 32):
        super().__init__()
        self.downsample = nn.ModuleList(
            nn.Sequential(
                nn.Conv1d(dim, dim, kernel_size=3, stride=2, padding=1),
                nn.GroupNorm(groups, dim),
            )
            for _ in range(levels - 1)
        )
        for layer in self.downsample:
            nn.init.xavier_uniform_(layer[0].weight)
            nn.init.constant_(layer[0].bias, 0.0)
        self.position = TemporalPositionEmbedding(dim)

    def forward(self, features: torch.Tensor, valid_mask: torch.Tensor, durations: torch.Tensor):
        levels = [features.transpose(1, 2)]
        masks = [valid_mask]
        for layer in self.downsample:
            source = layer(levels[-1])
            mask = F.interpolate(
                valid_mask[:, None].to(torch.float32), size=source.shape[-1], mode="nearest"
            ).squeeze(1).bool()
            levels.append(source.masked_fill(~mask[:, None], 0.0))
            masks.append(mask)
        levels = [source.transpose(1, 2) for source in levels]
        positions = [self.position(mask, durations).to(source.dtype) for source, mask in zip(levels, masks)]
        return levels, masks, positions


class TemporalDeformableAttention(nn.Module):
    def __init__(self, dim: int = 512, heads: int = 8, levels: int = 4, points: int = 4):
        super().__init__()
        if dim % heads:
            raise ValueError("The hidden dimension must be divisible by the number of heads.")
        self.dim = dim
        self.heads = heads
        self.levels = levels
        self.points = points
        self.head_dim = dim // heads
        self.offsets = nn.Linear(dim, heads * levels * points)
        self.weights = nn.Linear(dim, heads * levels * points)
        self.value_proj = nn.Linear(dim, dim)
        self.output_proj = nn.Linear(dim, dim)
        self._reset_parameters()

    def _reset_parameters(self):
        nn.init.constant_(self.offsets.weight, 0.0)
        angles = torch.arange(self.heads, dtype=torch.float32) * (2.0 * math.pi / self.heads)
        offsets = torch.stack((angles.cos(), angles.sin()), dim=-1)
        offsets = offsets / offsets.abs().max(dim=-1, keepdim=True)[0]
        offsets = offsets.view(self.heads, 1, 1, 2)[..., 0].repeat(1, self.levels, self.points)
        for index in range(self.points):
            offsets[:, :, index] *= index + 1
        offsets = offsets - offsets.mean(dim=2, keepdim=True)
        with torch.no_grad():
            self.offsets.bias.copy_(offsets.reshape(-1))
        nn.init.constant_(self.weights.weight, 0.0)
        nn.init.constant_(self.weights.bias, 0.0)
        nn.init.xavier_uniform_(self.value_proj.weight)
        nn.init.constant_(self.value_proj.bias, 0.0)
        nn.init.xavier_uniform_(self.output_proj.weight)
        nn.init.constant_(self.output_proj.bias, 0.0)

    def forward(
        self,
        query: torch.Tensor,
        reference: torch.Tensor,
        memories: Sequence[torch.Tensor],
        valid_masks: Sequence[torch.Tensor],
        prior: Optional[torch.Tensor] = None,
        eta: Optional[torch.Tensor] = None,
        n_perception: int = 0,
        return_samples: bool = False,
    ):
        batch, query_count, _ = query.shape
        if len(memories) != self.levels or len(valid_masks) != self.levels:
            raise ValueError("Feature-pyramid levels do not match the attention configuration.")
        reference = reference.reshape(batch, query_count, -1)[..., 0]
        offsets = self.offsets(query).view(batch, query_count, self.heads, self.levels, self.points)
        if eta is not None:
            offsets = scale_reasoning_offsets(offsets, eta, n_perception)
        lengths = torch.tensor([memory.shape[1] for memory in memories], device=query.device, dtype=query.dtype)
        locations = reference[:, :, None, None, None] + offsets / lengths[None, None, None, :, None]

        attention = self.weights(query).view(batch, query_count, self.heads, self.levels * self.points)
        attention = attention.softmax(dim=-1)
        if prior is not None:
            attention = reweight_with_temporal_prior(
                attention, locations, prior, n_perception=n_perception
            )
        attention = attention.view(batch, query_count, self.heads, self.levels, self.points)

        sampled_levels = []
        for level, (memory, mask) in enumerate(zip(memories, valid_masks)):
            value = self.value_proj(memory).masked_fill(~mask[..., None], 0.0)
            value = value.view(batch, memory.shape[1], self.heads, self.head_dim)
            value = value.permute(0, 2, 3, 1).reshape(batch * self.heads, self.head_dim, 1, memory.shape[1])
            level_locations = locations[:, :, :, level]
            grid = torch.stack((2.0 * level_locations - 1.0, torch.zeros_like(level_locations)), dim=-1)
            grid = grid.permute(0, 2, 1, 3, 4).reshape(batch * self.heads, query_count, self.points, 2)
            sampled = F.grid_sample(value, grid, mode="bilinear", padding_mode="border", align_corners=False)
            sampled = sampled.view(batch, self.heads, self.head_dim, query_count, self.points)
            sampled = sampled.permute(0, 3, 1, 4, 2)
            sampled_levels.append(sampled)

        samples = torch.stack(sampled_levels, dim=3)
        output = (samples * attention[..., None]).sum(dim=(3, 4)).reshape(batch, query_count, self.dim)
        output = self.output_proj(output)
        if return_samples:
            return output, samples, attention
        return output


class TemporalEncoderLayer(nn.Module):
    def __init__(self, dim: int = 512, heads: int = 8, levels: int = 4, points: int = 4, feedforward: int = 2048, dropout: float = 0.1):
        super().__init__()
        self.attention = TemporalDeformableAttention(dim, heads, levels, points)
        self.linear1 = nn.Linear(dim, feedforward)
        self.linear2 = nn.Linear(feedforward, dim)
        self.dropout = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, memories, valid_masks, positions):
        lengths = [memory.shape[1] for memory in memories]
        query = torch.cat([memory + position for memory, position in zip(memories, positions)], dim=1)
        reference = _temporal_references(valid_masks)
        flat = torch.cat(memories, dim=1)
        attended = self.attention(query, reference, memories, valid_masks)
        flat = self.norm1(flat + self.dropout(attended))
        feedforward = self.linear2(self.dropout(F.relu(self.linear1(flat))))
        flat = self.norm2(flat + self.dropout(feedforward))
        flat = torch.cat(
            [part.masked_fill(~mask[:, :, None], 0.0) for part, mask in zip(flat.split(lengths, dim=1), valid_masks)],
            dim=1,
        )
        return list(flat.split(lengths, dim=1))


class TemporalEncoder(nn.Module):
    def __init__(self, dim: int = 512, heads: int = 8, levels: int = 4, points: int = 4, layers: int = 6, feedforward: int = 2048, dropout: float = 0.1):
        super().__init__()
        self.level_embedding = nn.Parameter(torch.empty(levels, dim))
        nn.init.normal_(self.level_embedding)
        self.layers = nn.ModuleList(
            TemporalEncoderLayer(dim, heads, levels, points, feedforward, dropout)
            for _ in range(layers)
        )

    def forward(self, memories, valid_masks, positions):
        positions = [position + self.level_embedding[index] for index, position in enumerate(positions)]
        for layer in self.layers:
            memories = layer(memories, valid_masks, positions)
        return memories


class TemporalDecoderLayer(nn.Module):
    def __init__(self, dim: int = 512, heads: int = 8, levels: int = 4, points: int = 4, feedforward: int = 2048, dropout: float = 0.1):
        super().__init__()
        self.self_attention = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.cross_attention = TemporalDeformableAttention(dim, heads, levels, points)
        self.linear1 = nn.Linear(dim, feedforward)
        self.linear2 = nn.Linear(feedforward, dim)
        self.dropout = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.norm3 = nn.LayerNorm(dim)

    def forward(self, target, query_position, reference, memory, valid_masks, prior, eta, attention_mask, n_perception):
        query = target + query_position
        attended, _ = self.self_attention(
            query, query, target, attn_mask=attention_mask, need_weights=False
        )
        target = self.norm1(target + self.dropout(attended))
        attended = self.cross_attention(
            target + query_position,
            reference,
            memory,
            valid_masks,
            prior=prior,
            eta=eta,
            n_perception=n_perception,
        )
        target = self.norm2(target + self.dropout(attended))
        feedforward = self.linear2(self.dropout(F.relu(self.linear1(target))))
        return self.norm3(target + self.dropout(feedforward))


class MLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, layers: int = 3):
        super().__init__()
        dimensions = [input_dim] + [hidden_dim] * (layers - 1) + [output_dim]
        self.layers = nn.ModuleList(
            nn.Linear(start, end) for start, end in zip(dimensions[:-1], dimensions[1:])
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        for layer in self.layers[:-1]:
            value = F.relu(layer(value))
        return self.layers[-1](value)


class TemporalCaptioner(nn.Module):
    def __init__(self, vocab_size: int = 5747, dim: int = 512, heads: int = 8, levels: int = 4, points: int = 4, max_length: int = 30, dropout: float = 0.5):
        super().__init__()
        self.vocab_size = vocab_size
        self.max_length = max_length
        self.embedding = nn.Embedding(vocab_size + 1, dim)
        self.attention = TemporalDeformableAttention(dim, heads, levels, points)
        self.joint_query = nn.Linear(dim * 2, dim)
        self.context_projection = nn.Linear(dim // heads, dim)
        self.state_projection = nn.Linear(dim, dim)
        self.attention_score = nn.Linear(dim, 1)
        self.rnn = nn.LSTM(dim * 3, dim, num_layers=1, bias=False, dropout=dropout)
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(dim, vocab_size + 1)
        self.embedding.weight.data.uniform_(-0.1, 0.1)
        self.output.weight.data.uniform_(-0.1, 0.1)
        nn.init.constant_(self.output.bias, 0.0)

    def _step(self, token, state, query, reference, memories, masks):
        batch, count, dim = query.shape
        flat_query = query.reshape(batch * count, dim)
        flat_state = state[0][-1]
        joint = self.joint_query(torch.cat((flat_state, flat_query), dim=-1))[:, None]
        repeated_memories = [
            memory[:, None].expand(-1, count, -1, -1).reshape(batch * count, memory.shape[1], dim)
            for memory in memories
        ]
        repeated_masks = [
            mask[:, None].expand(-1, count, -1).reshape(batch * count, mask.shape[1])
            for mask in masks
        ]
        flat_reference = reference.reshape(batch * count, 1)
        _, samples, _ = self.attention(
            joint,
            flat_reference,
            repeated_memories,
            repeated_masks,
            return_samples=True,
        )
        sample_count = self.attention.levels * self.attention.points
        samples = samples.reshape(batch * count, self.attention.heads, sample_count, self.attention.head_dim)
        state_key = self.state_projection(flat_state)[:, None, None]
        scores = self.attention_score(torch.tanh(self.context_projection(samples) + state_key)).squeeze(-1)
        alpha = scores.softmax(dim=-1)
        context = (samples * alpha[..., None]).sum(dim=2).reshape(batch * count, dim)
        word = self.embedding(token.reshape(-1))
        rnn_input = torch.cat((word, context, flat_query), dim=-1).unsqueeze(0)
        output, state = self.rnn(rnn_input, state)
        logits = self.output(self.dropout(output.squeeze(0)))
        return logits.view(batch, count, -1), state

    def forward(self, query, reference, memories, masks, caption_tokens=None):
        batch, count, _ = query.shape
        state = (
            query.new_zeros(1, batch * count, query.shape[-1]),
            query.new_zeros(1, batch * count, query.shape[-1]),
        )
        if caption_tokens is not None:
            if caption_tokens.ndim != 3 or caption_tokens.shape[:2] != (batch, count):
                raise ValueError("caption_tokens must have shape [batch, reasoning_queries, length].")
            steps = []
            for index in range(caption_tokens.shape[-1] - 1):
                logits, state = self._step(
                    caption_tokens[:, :, index], state, query, reference, memories, masks,
                )
                steps.append(logits)
            return torch.stack(steps, dim=2) if steps else query.new_empty(batch, count, 0, self.vocab_size + 1)

        tokens = torch.zeros(batch, count, dtype=torch.long, device=query.device)
        finished = torch.zeros_like(tokens, dtype=torch.bool)
        generated = []
        with torch.no_grad():
            for _ in range(self.max_length):
                logits, state = self._step(
                    tokens, state, query, reference, memories, masks
                )
                tokens = logits.argmax(dim=-1)
                tokens = tokens.masked_fill(finished, 0)
                generated.append(tokens)
                finished |= tokens.eq(0)
                if finished.all():
                    break
        if not generated:
            return torch.empty(batch, count, 0, dtype=torch.long, device=query.device)
        return torch.stack(generated, dim=-1)


class SC_DVCForward(nn.Module):
    def __init__(
        self,
        dataset: str = "youcook2",
        vocabulary: Optional[Mapping[str, int]] = None,
        vocab_size: int = 5747,
    ):
        super().__init__()
        query_counts = {"youcook2": (100, 100), "activitynet": (5, 5)}
        if dataset not in query_counts:
            raise ValueError("dataset must be 'youcook2' or 'activitynet'.")
        self.dataset = dataset
        self.n_perception, self.n_reasoning = query_counts[dataset]
        self.input_dim = 768
        self.dim = 512
        self.temporal_positions = 200
        self.vocabulary = {str(word).lower(): int(index) for word, index in (vocabulary or {}).items()}
        if self.vocabulary:
            vocab_size = max(vocab_size, max(self.vocabulary.values()) + 1)
        self.index_to_word = {index: word for word, index in self.vocabulary.items()}

        self.visual_projection = nn.Sequential(
            nn.Conv1d(self.input_dim, self.dim, kernel_size=1),
            nn.GroupNorm(32, self.dim),
        )
        nn.init.xavier_uniform_(self.visual_projection[0].weight)
        nn.init.constant_(self.visual_projection[0].bias, 0.0)
        self.prompt = PromptModulation(self.dim, anchor_dim=self.dim)
        self.film = PromptFiLM(self.dim)
        self.multiscale = ConditionedMultiScaleFusion(self.dim, kernels=(3, 5, 7))
        self.relevance = TemporalRelevancePredictor(self.dim, conv_width=5)
        self.topology = TemporalTopologyGenerator(self.dim)
        self.pyramid = TemporalFeaturePyramid(self.dim)
        self.encoder = TemporalEncoder()
        self.query_bank = DualTrackQueryBank(self.n_perception, self.n_reasoning, self.dim)
        self.query_conditioner = ConditionReasoningQueries(self.dim, hidden_dim=2 * self.dim)
        self.attention_mask = asymmetric_attention_mask(self.n_perception, self.n_reasoning)
        self.reference_points = nn.Linear(self.dim, 1)
        self.decoder_layers = nn.ModuleList(TemporalDecoderLayer() for _ in range(6))
        self.boundary_head = MLP(self.dim, self.dim, 2, layers=3)
        self.class_head = nn.Linear(self.dim, 1)
        self.count_head = nn.Linear(self.dim, 11)
        self.refiner = GranularityEvidenceRefiner(self.dim)
        self.captioner = TemporalCaptioner(vocab_size=vocab_size)
        nn.init.constant_(self.class_head.bias, -math.log((1.0 - 0.01) / 0.01))
        nn.init.constant_(self.boundary_head.layers[-1].weight, 0.0)
        nn.init.constant_(self.boundary_head.layers[-1].bias, 0.0)
        with torch.no_grad():
            self.boundary_head.layers[-1].bias[1] = -2.0

    def _anchor_vectors(self, anchor_texts, anchor_features, batch_size: int, device: torch.device):
        if anchor_features is not None:
            if anchor_texts is not None:
                raise ValueError("Provide anchor_texts or anchor_features, not both.")
            anchor = torch.as_tensor(anchor_features, device=device, dtype=self.captioner.embedding.weight.dtype)
            if anchor.ndim == 1:
                anchor = anchor.unsqueeze(0).expand(batch_size, -1)
            if anchor.shape != (batch_size, self.dim):
                raise ValueError("anchor_features must have shape [batch, 512].")
            if not torch.isfinite(anchor).all():
                raise ValueError("anchor_features must contain only finite values.")
            return anchor, torch.ones(batch_size, dtype=torch.bool, device=device)
        if anchor_texts is None:
            texts = [""] * batch_size
        elif isinstance(anchor_texts, str):
            texts = [anchor_texts] * batch_size
        else:
            texts = list(anchor_texts)
            if len(texts) == 1 and batch_size > 1:
                texts *= batch_size
        if len(texts) != batch_size:
            raise ValueError("Anchor batch size does not match video features.")
        if any(text and not self.vocabulary for text in texts):
            raise ValueError("Pass the dataset vocabulary to encode anchor text.")
        tokenized = [
            [self.vocabulary.get(token, 0) for token in re.findall(r"[\w']+", text.lower())]
            for text in texts
        ]
        width = max((len(tokens) for tokens in tokenized), default=0)
        if width == 0:
            return torch.zeros(batch_size, self.dim, device=device), torch.zeros(batch_size, dtype=torch.bool, device=device)
        ids = torch.zeros(batch_size, width, dtype=torch.long, device=device)
        mask = torch.zeros(batch_size, width, dtype=torch.bool, device=device)
        for row, tokens in enumerate(tokenized):
            if tokens:
                ids[row, :len(tokens)] = torch.tensor(tokens, dtype=torch.long, device=device)
                mask[row, :len(tokens)] = True
        embedded = self.captioner.embedding(ids)
        vector = (embedded * mask[..., None]).sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp_min(1)
        return vector, mask.any(dim=1)

    def _resize_inputs(self, features, valid_mask):
        if features.ndim != 3 or features.shape[-1] != self.input_dim:
            raise ValueError("video_features must have shape [batch, time, 768].")
        if features.shape[1] != self.temporal_positions:
            features = F.interpolate(
                features.transpose(1, 2), size=self.temporal_positions, mode="nearest"
            ).transpose(1, 2)
            if valid_mask is not None:
                valid_mask = F.interpolate(
                    valid_mask[:, None].to(torch.float32), size=self.temporal_positions, mode="nearest"
                ).squeeze(1).bool()
        if valid_mask is None:
            valid_mask = torch.ones(features.shape[:2], dtype=torch.bool, device=features.device)
        if valid_mask.shape != features.shape[:2]:
            raise ValueError("video_mask must have shape [batch, time].")
        if not valid_mask.any(dim=1).all():
            raise ValueError("Each video must contain at least one valid temporal position.")
        return features.masked_fill(~valid_mask[..., None], 0.0), valid_mask

    def _decode_layers(self, query_position, memories, masks, prior, eta):
        target = torch.zeros_like(query_position)
        reference = self.reference_points(query_position).sigmoid()
        mask = self.attention_mask.to(device=query_position.device, dtype=query_position.dtype)
        for layer in self.decoder_layers:
            target = layer(
                target, query_position, reference, memories, masks, prior, eta,
                mask, self.n_perception,
            )
            delta = self.boundary_head(target)
            center = (_inverse_sigmoid(reference[..., 0]) + delta[..., 0]).sigmoid()
            duration = delta[..., 1].sigmoid()
            bounds = torch.stack((center - duration * 0.5, center + duration * 0.5), dim=-1).clamp(0.0, 1.0)
            reference = center.detach().unsqueeze(-1)
        return target, bounds

    def _caption_strings(self, token_ids):
        if not self.index_to_word:
            return None
        captions = []
        for batch in token_ids:
            batch_captions = []
            for sequence in batch:
                words = []
                for token in sequence.tolist():
                    if token == 0:
                        break
                    word = self.index_to_word.get(token)
                    if word is not None:
                        words.append(word)
                batch_captions.append(" ".join(words))
            captions.append(batch_captions)
        return captions

    def forward(
        self,
        video_features: torch.Tensor,
        focus: Union[str, Sequence[str], torch.Tensor],
        granularity: Union[str, Sequence[str], torch.Tensor],
        anchor_texts: Optional[Union[str, Sequence[Optional[str]]]] = None,
        anchor_features: Optional[torch.Tensor] = None,
        video_mask: Optional[torch.Tensor] = None,
        durations: Optional[torch.Tensor] = None,
        caption_tokens: Optional[torch.Tensor] = None,
    ):
        batch_size = video_features.shape[0]
        device = video_features.device
        focus_ids = _ids(focus, FOCUS_TO_ID, batch_size, device)
        granularity_ids = _ids(granularity, GRANULARITY_TO_ID, batch_size, device)
        features, valid_mask = self._resize_inputs(video_features, video_mask)
        if durations is None:
            durations = torch.full((batch_size,), self.temporal_positions, device=device)
            seconds = None
        else:
            durations = torch.as_tensor(durations, device=device).reshape(batch_size)
            if not torch.isfinite(durations).all() or (durations <= 0).any():
                raise ValueError("durations must contain positive finite values.")
            seconds = durations[:, None, None]
        anchor, anchor_present = self._anchor_vectors(anchor_texts, anchor_features, batch_size, device)
        control = self.prompt(focus_ids, granularity_ids, anchor, anchor_present)

        projected = self.visual_projection(features.transpose(1, 2)).transpose(1, 2)
        projected = projected.masked_fill(~valid_mask[..., None], 0.0)
        modulated = self.film(projected, control)
        evidence = self.multiscale(modulated, control).masked_fill(~valid_mask[..., None], 0.0)
        relevance = self.relevance(evidence, control).masked_fill(~valid_mask, 0.0)
        eta, prior, topology_weights = self.topology(control, relevance)

        memories, masks, positions = self.pyramid(evidence, valid_mask, durations)
        memories = self.encoder(memories, masks, positions)
        perception, reasoning = self.query_bank(batch_size)
        query_position = self.query_conditioner(perception, reasoning, control)
        decoded, all_bounds = self._decode_layers(query_position, memories, masks, prior, eta)

        reasoning_queries = decoded[:, self.n_perception:]
        bounds = all_bounds[:, self.n_perception:]
        scores = self.class_head(reasoning_queries).squeeze(-1).sigmoid()
        count_logits = self.count_head(reasoning_queries.max(dim=1)[0])
        event_count = count_logits.argmax(dim=-1).clamp(max=self.n_reasoning)
        refined = self.refiner(
            reasoning_queries,
            bounds,
            evidence,
            control,
            granularity_ids,
            valid_mask,
        )
        if caption_tokens is None:
            caption_ids = self.captioner(
                refined, bounds.mean(dim=-1), memories, masks
            )
            caption_logits = None
        else:
            caption_ids = None
            caption_logits = self.captioner(
                refined, bounds.mean(dim=-1), memories, masks, caption_tokens=caption_tokens,
            )

        events = []
        for batch_index in range(batch_size):
            amount = int(event_count[batch_index].item())
            selected = scores[batch_index].topk(amount).indices if amount else scores.new_empty((0,), dtype=torch.long)
            selected = selected[torch.argsort(bounds[batch_index, selected, 0])] if amount else selected
            rows = []
            for query_id in selected.tolist():
                row = {
                    "query_id": query_id,
                    "timestamps": bounds[batch_index, query_id],
                    "score": scores[batch_index, query_id],
                }
                if seconds is not None:
                    row["timestamps_seconds"] = bounds[batch_index, query_id] * seconds[batch_index, 0]
                if caption_ids is not None:
                    row["caption_token_ids"] = caption_ids[batch_index, query_id]
                    if self.index_to_word:
                        row["caption"] = self._caption_strings(caption_ids[batch_index:batch_index + 1, query_id:query_id + 1])[0][0]
                rows.append(row)
            events.append(rows)

        output = {
            "events": events,
            "normalized_bounds": bounds,
            "foreground_scores": scores,
            "event_count_logits": count_logits,
            "event_count": event_count,
            "temporal_relevance": relevance,
            "temporal_prior": prior,
            "topology_weights": topology_weights,
        }
        if caption_ids is not None:
            output["caption_token_ids"] = caption_ids
            output["captions"] = self._caption_strings(caption_ids)
        if caption_logits is not None:
            output["caption_logits"] = caption_logits
        return output
