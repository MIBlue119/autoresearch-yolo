---
title: "feat: Add macOS Apple Silicon (MPS) training support"
type: feat
date: 2026-03-12
---

# feat: Add macOS Apple Silicon (MPS) Training Support

## Overview

Enable autoresearch-yolo to train on macOS with Apple Silicon GPUs via PyTorch's MPS (Metal Performance Shaders) backend. Currently the project is hardcoded for NVIDIA CUDA — on a Mac it silently falls back to CPU, making training impractically slow.

## Problem Statement

All device selection, AMP, and memory tracking code assumes CUDA:
- `train.py` imports `torch.cuda.amp` directly and selects `device='0'` or `'cpu'`
- `prepare.py` uses `torch.cuda.max_memory_allocated()` for VRAM tracking
- `utils/torch_utils.py` has an outdated MPS check (`torch.has_mps` removed in PyTorch 2.0+)
- `utils/loss_tal.py` uses deprecated `torch.cuda.amp.autocast`
- `pyproject.toml` points to CUDA-only wheel index

**Result:** On a Mac, training runs on CPU (~10x slower than MPS).

## Proposed Solution

Make all device handling **tri-backend aware**: CUDA → MPS → CPU fallback chain. Disable AMP on MPS (unsupported as of PyTorch 2.4). Use device-agnostic PyTorch APIs where available.

## Key MPS Limitations

| Feature | CUDA | MPS | Workaround |
|---------|------|-----|------------|
| AMP / autocast | Yes | **No** | Disable AMP on MPS, train in float32 |
| Half-precision inference | Yes | Partial (buggy) | Use float32 for eval on MPS |
| GradScaler | Yes | **No** | Disable scaler on MPS |
| `max_memory_allocated()` | Yes | **No** | Use `torch.mps.current_allocated_memory()` (approximate) |
| `memory_reserved()` | Yes | **No** | Report 0 or use current_allocated |
| `synchronize()` | `torch.cuda.synchronize()` | `torch.mps.synchronize()` | Branch on device type |
| NMS | Native | Buggy | Already handled — moves to CPU (in `general.py:906`) |

## Implementation Plan

### Phase 1: Core Training (train.py) — CRITICAL

**`train.py:24`** — Replace CUDA-specific AMP import:
```python
# OLD: from torch.cuda import amp
# NEW: use device-agnostic API
import torch.amp
```

**`train.py:442`** — Fix device selection to detect MPS:
```python
# OLD: device = select_device('0' if torch.cuda.is_available() else 'cpu')
# NEW:
if torch.cuda.is_available():
    device = select_device('0')
elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
    device = select_device('mps')
else:
    device = select_device('cpu')
```

**`train.py:470`** — Guard GradScaler to CUDA only:
```python
# OLD: scaler = amp.GradScaler(enabled=USE_AMP)
# NEW:
use_amp = USE_AMP and device.type == 'cuda'
scaler = torch.amp.GradScaler(enabled=use_amp)
```

**`train.py:508`** — Use device-agnostic autocast:
```python
# OLD: with amp.autocast(enabled=USE_AMP):
# NEW:
with torch.amp.autocast(device_type=device.type, enabled=use_amp):
```

**`train.py:526`** — Add MPS memory reporting:
```python
# OLD: mem = f'{torch.cuda.memory_reserved() / 1E9 if torch.cuda.is_available() else 0:.3g}G'
# NEW:
if torch.cuda.is_available():
    mem = f'{torch.cuda.memory_reserved() / 1E9:.3g}G'
elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
    mem = f'{torch.mps.current_allocated_memory() / 1E9:.3g}G'
else:
    mem = '0G'
```

### Phase 2: Evaluation Harness (prepare.py)

**`prepare.py:274`** — Disable half precision on MPS:
```python
# OLD: half &= device.type != 'cpu'
# NEW:
half &= device.type == 'cuda'
```

**`prepare.py:441-442`** — Add MPS to `get_peak_vram_mb()`:
```python
def get_peak_vram_mb():
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / 1024 / 1024
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return torch.mps.current_allocated_memory() / 1024 / 1024
    return 0.0
```

**`prepare.py:448-449`** — Add MPS to `reset_vram_tracking()`:
```python
def reset_vram_tracking():
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        torch.mps.empty_cache()  # best we can do on MPS
```

### Phase 3: Utils Fixes

**`utils/torch_utils.py:95-101`** — Fix `device_count()` for macOS:
```python
def device_count():
    # Support macOS (MPS gives 1 device)
    if platform.system() == 'Darwin':
        return 1 if (hasattr(torch.backends, 'mps') and torch.backends.mps.is_available()) else 0
    assert platform.system() in ('Linux', 'Windows'), ...
    ...
```

**`utils/torch_utils.py:127`** — Fix outdated MPS check:
```python
# OLD: elif mps and getattr(torch, 'has_mps', False) and torch.backends.mps.is_available():
# NEW:
elif mps and hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
```

**`utils/torch_utils.py:140-144`** — Add MPS synchronization to `time_sync()`:
```python
def time_sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        torch.mps.synchronize()
    return time.time()
```

**`utils/torch_utils.py:186`** — Add MPS memory to `profile()`:
```python
if torch.cuda.is_available():
    mem = torch.cuda.memory_reserved() / 1E9
elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
    mem = torch.mps.current_allocated_memory() / 1E9
else:
    mem = 0
```

**`utils/torch_utils.py:194`** — Add MPS cache clearing:
```python
# After: torch.cuda.empty_cache()
if torch.cuda.is_available():
    torch.cuda.empty_cache()
elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
    torch.mps.empty_cache()
```

**`utils/general.py:162-174`** — Add MPS sync to `Profile` class:
```python
def __init__(self, t=0.0):
    self.t = t
    self.cuda = torch.cuda.is_available()
    self.mps = hasattr(torch.backends, 'mps') and torch.backends.mps.is_available()

def time(self):
    if self.cuda:
        torch.cuda.synchronize()
    elif self.mps:
        torch.mps.synchronize()
    return time.time()
```

**`utils/loss_tal.py:26`** — Use device-agnostic autocast:
```python
# OLD: with torch.cuda.amp.autocast(enabled=False):
# NEW:
with torch.amp.autocast(device_type=pred_score.device.type, enabled=False):
```

**`utils/autobatch.py`** — Add MPS early exit:
```python
# After the CPU check (line 28-29), add:
if device.type == 'mps':
    LOGGER.info(f'{prefix}MPS detected, using default batch-size {batch_size}')
    return batch_size
```

### Phase 4: Project Config

**`pyproject.toml:23-26`** — Remove CUDA-specific wheel index:
```toml
# REMOVE:
# [tool.uv]
# find-links = [
#     "https://download.pytorch.org/whl/cu128",
# ]

# REPLACE WITH:
[tool.uv]
# Default PyPI wheels include MPS support on macOS
# For CUDA systems, users can add: --find-links https://download.pytorch.org/whl/cu128
```

**`README.md:41`** — Update requirements:
```markdown
- NVIDIA GPU with CUDA, or Apple Silicon Mac (M1/M2/M3/M4)
```

**`program.md`** — Add MPS note to experimentation section:
```markdown
**Platform notes:**
- On NVIDIA GPUs: training uses CUDA with AMP (mixed precision) for speed
- On Apple Silicon Macs: training uses MPS backend in float32 (AMP not supported)
- MPS training is ~2-3x slower than CUDA but ~5-10x faster than CPU
```

## Acceptance Criteria

- [ ] `uv run train.py` automatically detects and uses MPS on Apple Silicon Mac
- [ ] Training runs without errors on MPS (no CUDA-specific crashes)
- [ ] AMP is automatically disabled on MPS (no manual config needed)
- [ ] Evaluation (mAP) runs correctly on MPS (uses float32, not half)
- [ ] Memory reporting shows approximate values on MPS (not just 0)
- [ ] `uv sync` installs correct PyTorch wheels on macOS (no CUDA index)
- [ ] Project still works identically on CUDA systems (no regressions)
- [ ] NMS continues to use CPU fallback on MPS (existing workaround preserved)

## Files Changed

| File | Changes |
|------|---------|
| `train.py` | Device selection, AMP guards, memory reporting (5 locations) |
| `prepare.py` | Half-precision guard, VRAM tracking (3 locations) |
| `utils/torch_utils.py` | device_count, select_device, time_sync, profile, empty_cache (5 locations) |
| `utils/general.py` | Profile class sync (1 location) |
| `utils/loss_tal.py` | Device-agnostic autocast (1 location) |
| `utils/autobatch.py` | MPS early exit (1 location) |
| `pyproject.toml` | Remove CUDA wheel index |
| `README.md` | Update GPU requirements |
| `program.md` | Add MPS platform note |

## Risk Analysis

- **Low risk**: All changes are additive guards (`if cuda... elif mps... else cpu`). CUDA path is unchanged.
- **MPS instability**: Some PyTorch ops may fail on MPS. The existing NMS CPU fallback pattern can be extended if needed.
- **Performance**: MPS float32 training will be slower than CUDA AMP. The 10-minute time budget still applies — agent just gets fewer training steps per experiment.

## References

- [PyTorch MPS Backend](https://pytorch.org/docs/stable/notes/mps.html)
- [torch.mps module](https://pytorch.org/docs/stable/mps.html)
- Existing MPS workaround in `utils/general.py:906-908` (NMS CPU fallback)
