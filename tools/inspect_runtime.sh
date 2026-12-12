#!/usr/bin/env bash
set -euo pipefail

python_bin=${PYTHON:-python}
if ! command -v "$python_bin" >/dev/null 2>&1; then
    printf 'Python executable not found: %s\n' "$python_bin" >&2
    exit 1
fi

"$python_bin" --version
if ! "$python_bin" -c 'import torch' >/dev/null 2>&1; then
    printf 'PyTorch is not installed for %s\n' "$python_bin" >&2
    exit 1
fi

"$python_bin" -c 'import torch; print("PyTorch:", torch.__version__); print("CUDA available:", torch.cuda.is_available()); print("PyTorch CUDA:", torch.version.cuda or "not available")'

if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader || true
else
    printf 'nvidia-smi not found\n'
fi
