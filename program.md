# autoresearch-yolo

This is an experiment to have the LLM do its own object detection research using YOLOv9.

## Setup

To set up a new experiment, work with the user to:

1. **Agree on a run tag**: propose a tag based on today's date (e.g. `mar12`). The branch `autoresearch/<tag>` must not already exist — this is a fresh run.
2. **Create the branch**: `git checkout -b autoresearch/<tag>` from current master.
3. **Read the in-scope files**: The repo is small. Read these files for full context:
   - `README.md` — repository context.
   - `prepare.py` — fixed constants, data prep, dataloader, evaluation. Do not modify.
   - `train.py` — the file you modify. Model architecture, optimizer, loss, training loop.
4. **Verify data exists**: Check that `~/.cache/autoresearch-yolo/coco/` contains images and labels. If not, tell the human to run `uv run prepare.py`.
5. **Initialize results.tsv**: Create `results.tsv` with just the header row. The baseline will be recorded after the first run.
6. **Confirm and go**: Confirm setup looks good.

Once you get confirmation, kick off the experimentation.

## Experimentation

Each experiment runs on a single GPU. The training script runs for a **fixed time budget of 10 minutes** (wall clock training time, excluding startup/eval overhead). You launch it simply as: `uv run train.py`.

**What you CAN do:**
- Modify `train.py` — this is the only file you edit. Everything is fair game: model architecture, optimizer, hyperparameters, loss function, augmentation settings, batch size, model size, detection head design, etc.

**What you CANNOT do:**
- Modify `prepare.py`. It is read-only. It contains the fixed evaluation, data loading, and training constants (time budget, image size, etc).
- Modify anything in `utils/` or `models/`. These are read-only supporting libraries.
- Install new packages or add dependencies. You can only use what's already in `pyproject.toml`.
- Modify the evaluation harness. The `evaluate_map` function in `prepare.py` is the ground truth metric.

**The goal is simple: get the highest val_map50_95 (mAP@0.50:0.95).** Since the time budget is fixed, you don't need to worry about training time — it's always 10 minutes. Everything is fair game: change the architecture, the optimizer, the hyperparameters, the batch size, the model size, the loss function, the augmentation strategy. The only constraint is that the code runs without crashing and finishes within the time budget.

**Platform notes:**
- On NVIDIA GPUs: training uses CUDA with AMP (mixed precision) for speed
- On Apple Silicon Macs: training uses MPS backend in float32 (AMP not supported on MPS)
- MPS training is slower than CUDA but much faster than CPU

**VRAM** is a soft constraint. Some increase is acceptable for meaningful mAP gains, but it should not blow up dramatically.

**Simplicity criterion**: All else being equal, simpler is better. A small improvement that adds ugly complexity is not worth it. Conversely, removing something and getting equal or better results is a great outcome — that's a simplification win. When evaluating whether to keep a change, weigh the complexity cost against the improvement magnitude. A 0.001 mAP improvement that adds 20 lines of hacky code? Probably not worth it. A 0.001 mAP improvement from deleting code? Definitely keep. An improvement of ~0 but much simpler code? Keep.

**The first run**: Your very first run should always be to establish the baseline, so you will run the training script as is.

## Output format

Once the script finishes it prints a summary like this:

```
---
val_map50_95:     0.053000
val_map50:        0.102000
precision:        0.350000
recall:           0.280000
training_seconds: 600.1
total_seconds:    680.5
peak_vram_mb:     12040.2
num_epochs:       3.2
num_params_M:     25.3
img_size:         640
```

You can extract the key metric from the log file:

```
grep "^val_map50_95:" run.log
```

## Logging results

When an experiment is done, log it to `results.tsv` (tab-separated, NOT comma-separated — commas break in descriptions).

The TSV has a header row and 6 columns:

```
commit	val_map50_95	val_map50	memory_gb	status	description
```

1. git commit hash (short, 7 chars)
2. val_map50_95 achieved (e.g. 0.053000) — use 0.000000 for crashes
3. val_map50 achieved (e.g. 0.102000) — use 0.000000 for crashes
4. peak memory in GB, round to .1f (e.g. 12.3 — divide peak_vram_mb by 1024) — use 0.0 for crashes
5. status: `keep`, `discard`, or `crash`
6. short text description of what this experiment tried

Example:

```
commit	val_map50_95	val_map50	memory_gb	status	description
a1b2c3d	0.053000	0.102000	11.8	keep	baseline
b2c3d4e	0.061000	0.115000	11.9	keep	increase backbone width 1.25x
c3d4e5f	0.051000	0.098000	12.0	discard	switch to AdamW optimizer
d4e5f6g	0.000000	0.000000	0.0	crash	double model depth (OOM)
```

## The experiment loop

The experiment runs on a dedicated branch (e.g. `autoresearch/mar12` or `autoresearch/mar12-gpu0`).

LOOP FOREVER:

1. Look at the git state: the current branch/commit we're on
2. Tune `train.py` with an experimental idea by directly hacking the code.
3. git commit
4. Run the experiment: `uv run train.py > run.log 2>&1` (redirect everything — do NOT use tee or let output flood your context)
5. Read out the results: `grep "^val_map50_95:\|^val_map50:\|^peak_vram_mb:" run.log`
6. If the grep output is empty, the run crashed. Run `tail -n 50 run.log` to read the Python stack trace and attempt a fix. If you can't get things to work after more than a few attempts, give up.
7. Record the results in the tsv (NOTE: do not commit the results.tsv file, leave it untracked by git)
8. If val_map50_95 improved (**higher**), you "advance" the branch, keeping the git commit
9. If val_map50_95 is equal or worse, you git reset back to where you started

The idea is that you are a completely autonomous researcher trying things out. If they work, keep. If they don't, discard. And you're advancing the branch so that you can iterate. If you feel like you're getting stuck in some way, you can rewind but you should probably do this very very sparingly (if ever).

**Timeout**: Each experiment should take ~12 minutes total (10 min training + ~2 min for startup/eval overhead). If a run exceeds 20 minutes, kill it and treat it as a failure (discard and revert).

**Crashes**: If a run crashes (OOM, or a bug, or etc.), use your judgment: If it's something dumb and easy to fix (e.g. a typo, a missing import), fix it and re-run. If the idea itself is fundamentally broken, just skip it, log "crash" as the status in the tsv, and move on.

**NEVER STOP**: Once the experiment loop has begun (after the initial setup), do NOT pause to ask the human if you should continue. Do NOT ask "should I keep going?" or "is this a good stopping point?". The human might be asleep, or gone from a computer and expects you to continue working *indefinitely* until you are manually stopped. You are autonomous. If you run out of ideas, think harder — read papers referenced in the code, re-read the in-scope files for new angles, try combining previous near-misses, try more radical architectural changes. The loop runs until the human interrupts you, period.

## Research directions to consider

Here are some ideas the agent might explore (non-exhaustive):

**Architecture:**
- Backbone depth/width scaling (depth_multiple, width_multiple)
- Different block types (CSP, ELAN, RepVGG, C2f, attention blocks)
- Neck modifications (BiFPN, PANet variants, extra scales)
- Detection head design (shared vs decoupled, different convolution types)
- Add attention mechanisms (SE, CBAM, ECA, coordinate attention)
- Try auxiliary training heads (PGI from full YOLOv9)

**Optimizer:**
- SGD vs AdamW vs Lion
- Learning rate (higher/lower initial LR)
- Warmup strategy (longer/shorter warmup, different warmup LR)
- LR schedule (cosine, linear, step, one-cycle)

**Loss:**
- Loss weight balancing (box, cls, dfl gains)
- Different IoU losses (GIoU, DIoU, CIoU, SIoU, WIoU)
- Varifocal loss vs BCE for classification
- DFL vs direct regression

**Augmentation:**
- Mosaic probability
- MixUp probability
- Copy-paste augmentation
- HSV augmentation intensity
- Geometric transforms (rotation, perspective)
- Image size vs batch size tradeoff

**Training:**
- Batch size optimization (larger batch = fewer updates but more stable)
- Gradient accumulation
- Mixed precision settings
- EMA decay rate

As an example use case, a user might leave you running while they sleep. If each experiment takes you ~12 minutes then you can run approx 5/hour, for a total of about 40 over the duration of the average human sleep. The user then wakes up to experimental results, all completed by you while they slept!
