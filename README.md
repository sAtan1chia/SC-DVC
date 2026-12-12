# SC-DVC Reference Implementation

This repository provides the core SC-DVC implementation and an example interface for loading SC-YouCook2 annotations and features.

## SC-Captions Dataset

The dataset is available through Google Drive:

[Download SC-Captions](https://drive.google.com/drive/folders/1KBkz1wI4DjUAoZ-aiYaGgug1Dqu0mBoI)

## SC-YouCook2 Interface Example

```python
from models.sc_dvc import make_sc_youcook2_loader

loader = make_sc_youcook2_loader(
    annotation_json="path/to/train.json",
    clip_feature_file="path/to/clipvitl14.pth",
    focus="scene",
    granularity="detailed",
    batch_size=2,
    shuffle=False,
)

batch = next(iter(loader))
print(batch["video_features"].shape)
```

`focus` accepts `action`, `scene`, or `subject`; `granularity` accepts `summary` or `detailed`.

## Tools

- `bash tools/check_inputs.sh <annotations.json> <clip_features.pth>` checks the input files and validates the annotation JSON when `jq` is installed.
- `bash tools/inspect_runtime.sh` reports Python, PyTorch, CUDA, and GPU information.

## Code Release

A more detailed and complete implementation will be released in a future update.
