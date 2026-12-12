#!/bin/bash

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

cd "$PROJECT_ROOT"

echo "Starting Distributed LLM Engineering Platform"

echo "Checking Python environment..."

python --version

echo "Checking GPU availability..."

python - <<'PY'
import torch

print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("GPU count:", torch.cuda.device_count())

if not torch.cuda.is_available():
    raise RuntimeError("CUDA is not available.")

if torch.cuda.device_count() != 2:
    raise RuntimeError(
        f"Expected 2 GPUs, found {torch.cuda.device_count()}."
    )

for index in range(torch.cuda.device_count()):
    print(f"GPU {index}: {torch.cuda.get_device_name(index)}")
PY

echo "Preparing dataset..."

python -m data.prepare_dataset

echo "Starting distributed training..."

torchrun \
    --standalone \
    --nnodes=1 \
    --nproc_per_node=2 \
    -m pipeline.complete_pipeline

echo "Distributed LLM Engineering Platform completed."
