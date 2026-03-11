# autoresearch-yolo

Autonomous YOLO object detection research, powered by AI agents.

Adapted from [karpathy/autoresearch](https://github.com/karpathy/autoresearch) — applies the same autonomous experimentation loop to YOLOv9/GELAN object detection instead of GPT pretraining.

## How it works

An AI coding agent autonomously modifies `train.py` to experiment with model architecture, hyperparameters, loss functions, and augmentation strategies. Each experiment trains for a fixed 10-minute time budget on COCO. If mAP improves, keep the change. If not, discard and try something else. Repeat indefinitely.

## Quick start

```bash
# Install dependencies
uv sync

# Download COCO dataset (~20GB)
uv run prepare.py

# Run the agent
claude --prompt-file program.md
```

## Files

| File | Purpose | Agent modifies? |
|------|---------|----------------|
| `train.py` | Model, optimizer, loss, training loop | **YES** |
| `prepare.py` | Data loading, evaluation, constants | No |
| `program.md` | Agent instructions | No |
| `utils/` | YOLOv9 utility libraries | No |
| `models/` | Model building blocks | No |

## Metric

**val_map50_95** (mAP@0.50:0.95 on COCO val2017) — higher is better.

## Requirements

- Python 3.10+
- NVIDIA GPU with CUDA, or Apple Silicon Mac (M1/M2/M3/M4 with MPS)
- ~20GB disk for COCO dataset
- [uv](https://github.com/astral-sh/uv) package manager
