# SC-DVC Reference Implementation

Paper-facing SC-DVC algorithm components and a minimal SC-YouCook2 input entry. The method code and dataset/feature reader are kept together in `models/sc_dvc.py`. This is not a complete training or evaluation pipeline.

## Files

- `models/sc_dvc.py`: prompt conditioning, temporal evidence/topology, dual-track query helpers, granularity refinement, objectives, and SC-YouCook2 JSON/CLIP feature loading.
- `configs/config.yaml`: paper-reported settings and explicitly marked unresolved details.

Install PyTorch appropriate for your CPU/CUDA setup, then use the loader:

```python
from models.sc_dvc import make_sc_youcook2_loader

loader = make_sc_youcook2_loader(
    annotation_json="release_artifact/SC-YouCook2/train.json",
    clip_feature_file="data/yc2/features/clipvitl14.pth",
    batch_size=2,
    focus="scene",
    granularity="detailed",
    shuffle=False,
)
batch = next(iter(loader))  # video_features: [B, 200, 768]
```

The feature file is expected to be a PyTorch dictionary `{video_id: tensor[T, 768]}`. Variable-length features are resampled to 200 positions with nearest-neighbor interpolation by default; the paper specifies 200 positions but does not specify the interpolation rule. Scene/subject anchor text is returned without assuming an unreported text encoder.

This compact reference omits the backbone, training loop, and evaluation pipeline. See `LICENSE` for the upstream MIT notice.
