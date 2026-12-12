import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

class PromptModulation(nn.Module):
    def __init__(
        self,
        dim: int,
        anchor_dim: int,
        num_focuses: int = 3,
        num_granularities: int = 2,
    ):
        super().__init__()
        self.focus_embedding = nn.Embedding(num_focuses, dim)
        self.granularity_embedding = nn.Embedding(num_granularities, dim)
        self.anchor_projection = nn.Linear(anchor_dim, dim, bias=False)
        self.norm = nn.LayerNorm(dim)
        self.adaln = nn.Linear(dim, 2 * dim)
        nn.init.zeros_(self.adaln.weight)
        nn.init.zeros_(self.adaln.bias)

    def forward(
        self,
        focus_id: torch.Tensor,
        granularity_id: torch.Tensor,
        anchor: Optional[torch.Tensor] = None,
        anchor_present: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        control = self.focus_embedding(focus_id) + self.granularity_embedding(granularity_id)
        if anchor is not None:
            anchor = self.anchor_projection(anchor)
            if anchor_present is not None:
                anchor = anchor * anchor_present.to(anchor.dtype).reshape(-1, 1)
            control = control + anchor
        scale, shift = self.adaln(control).chunk(2, dim=-1)
        return control + scale * self.norm(control) + shift


class PromptFiLM(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.to_scale_shift = nn.Linear(dim, 2 * dim)
        nn.init.zeros_(self.to_scale_shift.weight)
        nn.init.zeros_(self.to_scale_shift.bias)
        with torch.no_grad():
            self.to_scale_shift.bias[:dim].fill_(1.0)

    def forward(self, features: torch.Tensor, control: torch.Tensor) -> torch.Tensor:
        scale, shift = self.to_scale_shift(control).chunk(2, dim=-1)
        return scale.unsqueeze(1) * features + shift.unsqueeze(1)


class ConditionedMultiScaleFusion(nn.Module):
    def __init__(self, dim: int, kernels: Sequence[int] = (3, 5, 7)):
        super().__init__()
        if not kernels or any(kernel % 2 == 0 for kernel in kernels):
            raise ValueError("Provide one or more odd temporal kernels.")
        self.branches = nn.ModuleList(
            nn.Conv1d(dim, dim, kernel_size=kernel, padding=kernel // 2) for kernel in kernels
        )
        self.router = nn.Linear(dim, len(kernels))

    def forward(self, features: torch.Tensor, control: torch.Tensor) -> torch.Tensor:
        weights = self.router(control).softmax(dim=-1)
        channels_first = features.transpose(1, 2)
        outputs = torch.stack([branch(channels_first) for branch in self.branches], dim=1)
        return (outputs * weights[:, :, None, None]).sum(dim=1).transpose(1, 2)


class TemporalRelevancePredictor(nn.Module):
    def __init__(self, dim: int, conv_width: int = 5):
        super().__init__()
        if conv_width % 2 == 0:
            raise ValueError("conv_width must be odd to preserve sequence length.")
        self.visual_projection = nn.Linear(dim, dim)
        self.control_projection = nn.Linear(dim, dim)
        self.temporal_conv = nn.Conv1d(1, 1, kernel_size=conv_width, padding=conv_width // 2)

    def forward(self, features: torch.Tensor, control: torch.Tensor) -> torch.Tensor:
        visual = self.visual_projection(features)
        prompt = self.control_projection(control)
        scores = torch.einsum("btd,bd->bt", visual, prompt) / math.sqrt(visual.shape[-1])
        return torch.sigmoid(self.temporal_conv(scores.unsqueeze(1)).squeeze(1))


def topology_priors(
    relevance: torch.Tensor,
    pool_kernel: int = 9,
    gamma_p: float = 2.0,
    tau: float = 0.5,
    epsilon: float = 0.1,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if pool_kernel % 2 == 0:
        raise ValueError("pool_kernel must be odd to preserve sequence length.")
    if epsilon <= 0:
        raise ValueError("epsilon must be positive.")
    band = relevance.clamp(0.0, 1.0).pow(gamma_p)
    block = F.max_pool1d(
        relevance.unsqueeze(1), kernel_size=pool_kernel, stride=1, padding=pool_kernel // 2
    ).squeeze(1)
    comb = torch.sigmoid((relevance - tau) / epsilon)
    return band, block, comb


class TemporalTopologyGenerator(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.sampling_scale = nn.Linear(dim, 1)
        self.topology_router = nn.Linear(dim, 3)

    def forward(self, control: torch.Tensor, relevance: torch.Tensor):
        eta = torch.sigmoid(self.sampling_scale(control))
        weights = self.topology_router(control).softmax(dim=-1)
        band, block, comb = topology_priors(relevance)
        prior = weights[:, 0:1] * band + weights[:, 1:2] * block + weights[:, 2:3] * comb
        return eta, prior, weights


def build_temporal_relevance_target(
    micro_segments: Sequence[Sequence[Tuple[float, float]]],
    num_steps: int,
    gaussian_std: float,
    device=None,
    dtype=torch.float32,
) -> torch.Tensor:
    if num_steps <= 0 or gaussian_std <= 0:
        raise ValueError("num_steps and gaussian_std must be positive.")
    positions = torch.linspace(0.0, 1.0, num_steps, device=device, dtype=dtype)
    target = torch.zeros((len(micro_segments), num_steps), device=device, dtype=dtype)
    for batch_id, segments in enumerate(micro_segments):
        for start, end in segments:
            start = min(max(float(start), 0.0), 1.0)
            end = min(max(float(end), start), 1.0)
            center = 0.5 * (start + end)
            peak = torch.exp(-0.5 * ((positions - center) / gaussian_std).square())
            target[batch_id] = torch.maximum(target[batch_id], peak)
    return target


def temporal_relevance_bce(
    prediction: torch.Tensor, target: torch.Tensor, valid_mask: torch.Tensor = None
) -> torch.Tensor:
    eps = torch.finfo(prediction.dtype).eps
    prediction = prediction.clamp(eps, 1.0 - eps)
    if valid_mask is None:
        return F.binary_cross_entropy(prediction, target)
    if not valid_mask.any():
        return prediction.sum() * 0.0
    return F.binary_cross_entropy(prediction[valid_mask], target[valid_mask])


class DualTrackQueryBank(nn.Module):
    def __init__(self, n_perception: int, n_reasoning: int, dim: int):
        super().__init__()
        self.n_perception = n_perception
        self.perception = nn.Parameter(torch.empty(n_perception, dim))
        self.reasoning = nn.Parameter(torch.empty(n_reasoning, dim))
        nn.init.normal_(self.perception, std=0.02)
        nn.init.normal_(self.reasoning, std=0.02)

    def forward(self, batch_size: int):
        perception = self.perception.unsqueeze(0).expand(batch_size, -1, -1)
        reasoning = self.reasoning.unsqueeze(0).expand(batch_size, -1, -1)
        return perception, reasoning


def asymmetric_attention_mask(n_perception: int, n_reasoning: int, device=None) -> torch.Tensor:
    mask = torch.zeros((n_perception + n_reasoning,) * 2, device=device)
    mask[:n_perception, n_perception:] = float("-inf")
    return mask


class ConditionReasoningQueries(nn.Module):
    def __init__(self, dim: int, hidden_dim: int = None):
        super().__init__()
        hidden_dim = hidden_dim or 2 * dim
        self.gate = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, dim),
            nn.Sigmoid(),
        )
        self.lambda_logit = nn.Parameter(torch.zeros(()))

    def forward(self, perception: torch.Tensor, reasoning: torch.Tensor, control: torch.Tensor):
        gate = self.gate(control).unsqueeze(1)
        strength = self.lambda_logit.sigmoid()
        reasoning = (1.0 - strength) * reasoning + strength * (reasoning * gate)
        return torch.cat((perception, reasoning), dim=1)


def scale_reasoning_offsets(offsets: torch.Tensor, eta: torch.Tensor, n_perception: int):
    result = offsets.clone()
    result[:, n_perception:] *= eta.reshape(-1, 1, 1, 1, 1)
    return result


def reweight_with_temporal_prior(
    attention: torch.Tensor,
    sampling_locations: torch.Tensor,
    prior: torch.Tensor,
    n_perception: int,
    epsilon: float = 1e-6,
) -> torch.Tensor:
    batch, total_queries, heads, points = attention.shape
    loc_batch, loc_queries, loc_heads, levels, samples = sampling_locations.shape
    if (batch, total_queries, heads) != (loc_batch, loc_queries, loc_heads):
        raise ValueError("Attention and sampling-location dimensions do not align.")
    if points != levels * samples:
        raise ValueError("Attention's last dimension must equal levels * samples.")

    locations = sampling_locations[:, n_perception:].clamp(0, 1)
    positions = locations * (prior.shape[1] - 1)
    lower = positions.floor().long()
    upper = (lower + 1).clamp(max=prior.shape[1] - 1)
    weight = positions - lower.to(positions.dtype)
    lower = lower.reshape(batch, -1)
    upper = upper.reshape(batch, -1)
    expanded_prior = prior[:, None, :].expand(-1, lower.shape[1], -1)
    lower_value = expanded_prior.gather(2, lower.unsqueeze(-1)).squeeze(-1)
    upper_value = expanded_prior.gather(2, upper.unsqueeze(-1)).squeeze(-1)
    sampled_prior = (
        lower_value * (1.0 - weight.reshape(batch, -1))
        + upper_value * weight.reshape(batch, -1)
    ).reshape(batch, total_queries - n_perception, heads, points)

    reasoning_attention = attention[:, n_perception:] * sampled_prior
    reasoning_attention = reasoning_attention / (reasoning_attention.sum(dim=-1, keepdim=True) + epsilon)
    return torch.cat((attention[:, :n_perception], reasoning_attention), dim=1)


def reasoning_track_for_inference(decoded_queries: torch.Tensor, n_perception: int):
    return decoded_queries[:, n_perception:]


class GranularityEvidenceRefiner(nn.Module):
    def __init__(self, dim: int, num_granularities: int = 2):
        super().__init__()
        self.query_norm = nn.LayerNorm(dim)
        self.memory_norm = nn.LayerNorm(dim)
        self.query_projection = nn.Linear(dim, dim)
        self.key_projection = nn.Linear(dim, dim)
        self.value_projection = nn.Linear(dim, dim)
        self.kappa_projection = nn.Linear(dim, 1)
        self.granularity_embedding = nn.Embedding(num_granularities, dim)
        self.route_projection = nn.Sequential(
            nn.Linear(2 * dim, dim), nn.ReLU(inplace=True), nn.Linear(dim, dim)
        )
        self.gate_vector = nn.Parameter(torch.zeros(dim))
        self.gate_bias = nn.Parameter(torch.zeros(()))

    @staticmethod
    def _macro(memory: torch.Tensor, bounds: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        batch, length, dim = memory.shape
        queries = bounds.shape[1]
        positions = torch.linspace(0.0, 1.0, length, device=memory.device, dtype=bounds.dtype)
        macro = memory.new_zeros((batch, queries, dim))
        for b in range(batch):
            valid_indices = torch.where(valid[b])[0]
            if valid_indices.numel() == 0:
                continue
            for q in range(queries):
                start, end = bounds[b, q].unbind(-1)
                indices = torch.where(valid[b] & (positions >= start) & (positions <= end))[0]
                if indices.numel() == 0:
                    center = (start + end) * 0.5
                    nearest = (positions[valid_indices] - center).abs().argmin()
                    indices = valid_indices[nearest].reshape(1)
                macro[b, q] = memory[b, indices].amax(dim=0)
        return macro

    def _micro(
        self,
        queries: torch.Tensor,
        control: torch.Tensor,
        memory: torch.Tensor,
        valid: torch.Tensor,
    ):
        q = self.query_projection(self.query_norm(queries))
        normalized_memory = self.memory_norm(memory)
        k = self.key_projection(normalized_memory)
        v = self.value_projection(normalized_memory)
        logits = torch.einsum("bnd,btd->bnt", q, k) / math.sqrt(q.shape[-1])
        logits = logits.masked_fill(~valid[:, None, :], torch.finfo(logits.dtype).min)
        keep_ratio = torch.sigmoid(self.kappa_projection(control)).squeeze(-1)
        valid_count = valid.sum(dim=-1)
        keep_count = torch.ceil(keep_ratio * valid_count.clamp_min(1)).long().clamp_min(1)

        micro = memory.new_zeros(queries.shape)
        for b in range(queries.shape[0]):
            if valid_count[b].item() == 0:
                continue
            count = min(int(keep_count[b].item()), int(valid_count[b].item()))
            for qid in range(queries.shape[1]):
                values, indices = torch.topk(logits[b, qid], k=count)
                weights = F.softmax(values, dim=-1)
                micro[b, qid] = torch.sum(weights.unsqueeze(-1) * v[b, indices], dim=0)
        return micro

    def forward(
        self,
        event_queries: torch.Tensor,
        bounds: torch.Tensor,
        memory: torch.Tensor,
        control: torch.Tensor,
        granularity_id: torch.Tensor,
        valid_mask: torch.Tensor = None,
    ) -> torch.Tensor:
        batch, length, _ = memory.shape
        if valid_mask is None:
            valid_mask = torch.ones((batch, length), dtype=torch.bool, device=memory.device)
        macro = self._macro(memory, bounds, valid_mask)
        micro = self._micro(event_queries, control, memory, valid_mask)
        granularity = self.granularity_embedding(granularity_id)
        route = self.route_projection(torch.cat((control, granularity), dim=-1))
        gate = torch.sigmoid(torch.einsum("bd,d->b", route, self.gate_vector) + self.gate_bias)
        summary = granularity_id.reshape(-1) == 0
        rho = torch.where(summary, 0.5 * (1.0 + gate), 0.5 * gate).view(batch, 1, 1)
        return rho * macro + (1.0 - rho) * micro


@dataclass(frozen=True)
class LossCoefficients:
    caption: float
    count: float
    perception_localization: float
    temporal: float
    identity: float
    auxiliary: float


def compose_training_loss(
    localization_reasoning: torch.Tensor,
    caption_reasoning: torch.Tensor,
    count: torch.Tensor,
    localization_perception: torch.Tensor,
    temporal: torch.Tensor,
    identity: torch.Tensor,
    auxiliary: torch.Tensor,
    coefficients: LossCoefficients,
) -> torch.Tensor:
    return (
        localization_reasoning
        + coefficients.caption * caption_reasoning
        + coefficients.count * count
        + coefficients.perception_localization * localization_perception
        + coefficients.temporal * temporal
        + coefficients.identity * identity
        + coefficients.auxiliary * auxiliary
    )


def temporal_iou_matrix(query_segments: torch.Tensor, candidate_segments: torch.Tensor) -> torch.Tensor:
    inter_start = torch.maximum(query_segments[:, None, 0], candidate_segments[None, :, 0])
    inter_end = torch.minimum(query_segments[:, None, 1], candidate_segments[None, :, 1])
    intersection = (inter_end - inter_start).clamp_min(0.0)
    q_duration = (query_segments[:, 1] - query_segments[:, 0]).clamp_min(0.0)
    c_duration = (candidate_segments[:, 1] - candidate_segments[:, 0]).clamp_min(0.0)
    union = q_duration[:, None] + c_duration[None, :] - intersection
    return intersection / union.clamp_min(torch.finfo(intersection.dtype).eps)


def select_temporal_hard_negatives(
    query_segments: torch.Tensor,
    query_conditions: torch.Tensor,
    candidate_segments: torch.Tensor,
    candidate_conditions: torch.Tensor,
) -> torch.Tensor:
    iou = temporal_iou_matrix(query_segments, candidate_segments)
    other_condition = query_conditions[:, None] != candidate_conditions[None, :]
    if (~other_condition.any(dim=1)).any():
        raise ValueError("Each positive needs a candidate caption from another condition.")
    return iou.masked_fill(~other_condition, float("-inf")).argmax(dim=1)


def condition_separation_triplet_loss(
    event_repr: torch.Tensor,
    positive_caption: torch.Tensor,
    temporally_matched_negative_caption: torch.Tensor,
    margin: float = 0.3,
) -> torch.Tensor:
    event = F.normalize(event_repr, dim=-1)
    positive = F.normalize(positive_caption, dim=-1)
    negative = F.normalize(temporally_matched_negative_caption, dim=-1)
    positive_similarity = F.cosine_similarity(event, positive, dim=-1)
    negative_similarity = F.cosine_similarity(event, negative, dim=-1)
    return F.relu(margin + negative_similarity - positive_similarity).mean()


FOCUS_TO_ID = {"action": 0, "scene": 1, "subject": 2}
GRANULARITY_TO_ID = {"summary": 0, "detailed": 1}


class SCYouCook2Dataset(Dataset):
    def __init__(
        self,
        annotation_json: str,
        clip_feature_file: str,
        focus: str = "random",
        granularity: str = "random",
        expected_feature_dim: Optional[int] = 768,
        temporal_positions: Optional[int] = 200,
        resample_mode: str = "nearest",
    ):
        if focus not in (*FOCUS_TO_ID, "random"):
            raise ValueError(f"focus must be one of {tuple(FOCUS_TO_ID)} or 'random'")
        if granularity not in (*GRANULARITY_TO_ID, "random"):
            raise ValueError(f"granularity must be one of {tuple(GRANULARITY_TO_ID)} or 'random'")
        if resample_mode not in ("nearest", "linear"):
            raise ValueError("resample_mode must be 'nearest' or 'linear'.")

        with open(annotation_json, "r", encoding="utf-8") as stream:
            self.annotations = json.load(stream)
        if not isinstance(self.annotations, dict):
            raise ValueError("SC-YouCook2 annotations must map video IDs to video records.")

        feature_path = Path(clip_feature_file)
        if not feature_path.is_file():
            raise FileNotFoundError(f"CLIP feature file not found: {feature_path}")
        self.clip_features = torch.load(feature_path, map_location="cpu", weights_only=True)
        if not isinstance(self.clip_features, dict):
            raise ValueError("Expected the CLIP feature file to contain {video_id: tensor}.")

        self.video_ids = list(self.annotations)
        self.focus = focus
        self.granularity = granularity
        self.expected_feature_dim = expected_feature_dim
        self.temporal_positions = temporal_positions
        self.resample_mode = resample_mode

    def __len__(self) -> int:
        return len(self.video_ids)

    def __getitem__(self, index: int) -> Dict:
        video_id = str(self.video_ids[index])
        record = self.annotations[video_id]
        focus = random.choice(tuple(FOCUS_TO_ID)) if self.focus == "random" else self.focus
        granularity = (
            random.choice(tuple(GRANULARITY_TO_ID))
            if self.granularity == "random"
            else self.granularity
        )

        feature = self.clip_features.get(video_id)
        if feature is None:
            raise KeyError(f"No pre-extracted CLIP feature for video_id={video_id}")
        feature = torch.as_tensor(feature, dtype=torch.float32)
        if feature.ndim != 2:
            raise ValueError(f"Expected [T, D] features for {video_id}, got {tuple(feature.shape)}")
        if self.expected_feature_dim is not None and feature.shape[1] != self.expected_feature_dim:
            raise ValueError(
                f"Expected feature_dim={self.expected_feature_dim}, got {feature.shape[1]} for {video_id}"
            )
        if self.temporal_positions is not None and feature.shape[0] != self.temporal_positions:
            feature = F.interpolate(
                feature.transpose(0, 1).unsqueeze(0),
                size=self.temporal_positions,
                mode=self.resample_mode,
                **({"align_corners": False} if self.resample_mode == "linear" else {}),
            ).squeeze(0).transpose(0, 1).contiguous()

        duration = float(record["duration"])
        if duration <= 0:
            raise ValueError(f"Video duration must be positive for video_id={video_id}")
        branch = next(
            (ann for ann in record.get("annotations", []) if ann.get("condition") == focus), None
        )
        if branch is None:
            raise KeyError(f"Missing {focus!r} annotations for video_id={video_id}")

        segments = []
        for segment in branch.get("segments", []):
            start, end = map(float, segment["timestamps"])
            sentence = segment.get("sentence", "")
            caption = sentence.get(granularity, "") if isinstance(sentence, dict) else str(sentence)
            anchor_key = {"scene": "target_scene", "subject": "target_subject"}.get(focus)
            anchor_text = segment.get(anchor_key) if anchor_key else None
            normalized_start = min(1.0, max(0.0, start / duration))
            normalized_end = min(1.0, max(0.0, end / duration))
            segments.append(
                {
                    "timestamps": [start, end],
                    "normalized_interval": [normalized_start, max(normalized_start, normalized_end)],
                    "caption": caption,
                    "anchor_text": anchor_text,
                    "merged_actions": segment.get("merged_actions", []),
                }
            )

        return {
            "video_id": video_id,
            "video_features": feature,
            "duration": duration,
            "focus": focus,
            "focus_id": FOCUS_TO_ID[focus],
            "granularity": granularity,
            "granularity_id": GRANULARITY_TO_ID[granularity],
            "segments": segments,
        }


def collate_sc_youcook2(batch: List[Dict]) -> Dict:
    batch_size = len(batch)
    max_steps = max(item["video_features"].shape[0] for item in batch)
    feature_dim = batch[0]["video_features"].shape[1]
    features = torch.zeros(batch_size, max_steps, feature_dim, dtype=torch.float32)
    video_mask = torch.zeros(batch_size, max_steps, dtype=torch.bool)
    for row, item in enumerate(batch):
        steps = item["video_features"].shape[0]
        features[row, :steps] = item["video_features"]
        video_mask[row, :steps] = True

    return {
        "video_features": features,
        "video_mask": video_mask,
        "video_ids": [item["video_id"] for item in batch],
        "durations": torch.tensor([item["duration"] for item in batch], dtype=torch.float32),
        "focus_ids": torch.tensor([item["focus_id"] for item in batch], dtype=torch.long),
        "granularity_ids": torch.tensor(
            [item["granularity_id"] for item in batch], dtype=torch.long
        ),
        "segments": [item["segments"] for item in batch],
    }


def make_sc_youcook2_loader(
    annotation_json: str,
    clip_feature_file: str,
    batch_size: int = 1,
    focus: str = "random",
    granularity: str = "random",
    shuffle: bool = True,
    num_workers: int = 0,
    temporal_positions: Optional[int] = 200,
    resample_mode: str = "nearest",
) -> DataLoader:
    dataset = SCYouCook2Dataset(
        annotation_json=annotation_json,
        clip_feature_file=clip_feature_file,
        focus=focus,
        granularity=granularity,
        temporal_positions=temporal_positions,
        resample_mode=resample_mode,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_sc_youcook2,
    )
