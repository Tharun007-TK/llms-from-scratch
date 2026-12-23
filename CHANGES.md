# Changes — v2 training setup (23 Dec 2026)

## Why
v1 (`train_colab.ipynb`) produced gibberish. Not an export problem (that was fixed earlier — see
`06_export-to-huggingface/02_bonus_debugging-the-export/`), but a training one:

- **Too little, too narrow data.** 131M parameters trained only on ~10.6M GST tokens. v1 ran
  11,250 steps × 8 × 1,023 tokens ≈ 92M tokens ≈ 9 passes over the corpus → memorisation, no English.
- **Weak optimisation.** ~8K tokens per optimizer step (the README mentioned gradient accumulation,
  but the notebook had none), constant LR, no warmup, no decay.
- **Notebook bugs.** Activation checkpointing was only switched on in eval (where it does nothing);
  `last.pt` was saved before `best_val_loss` / `no_improve_count` were updated; GradScaler and CUDA RNG
  state weren't checkpointed; `torch` was never imported in the notebook namespace.

## Added
- `05_training/01_main-chapter-code/train_2stage.py` — two-stage training (FineWeb-Edu pretraining →
  GST anneal), GST-pass guard (≤4), 0.5M tokens/step, warmup-flat-decay LR, bf16/fp16 auto,
  `torch.compile`, atomic checkpoints every 30 min with full state (model, optimizer, scaler, step,
  torch/CUDA/NumPy RNG), rollback snapshots every 600 steps, separate FineWeb/GST validation loss,
  sample generations at every eval, `--smoke-test`, `--prepare-gst`.
- `05_training/01_main-chapter-code/train_colab_v2.ipynb` — runs the whole pipeline on Colab with
  everything stored on Google Drive; picks micro-batch from the GPU.
- `CHANGES.md` (this file).
- `05_training/01_main-chapter-code/train_aws.ipynb` — runs the pipeline on AWS EC2 g6e.xlarge (L40S) in the
  background with `nohup`, with optional S3 backup and auto-stop after a successful run; `train_2stage.py` now picks
  bf16 only on compute capability ≥ 8 and sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.

## Changed
- `prepare_fineweb.py` — `--out-dir`, `--target-tokens` (default now 1.7B, enough for v2 without
  repeating FineWeb), `--config`; atomic shard writes that are never overwritten, so a re-run after a
  disconnect is safe; worker count suited to Colab's 2 CPUs.
- `06_export-to-huggingface/01_main-chapter-code/export_fingpt.py` — `--ckpt` and `--out` arguments
  (use `--ckpt .../final.pt` for v2). Also fixes the default `best.pt` path, which pointed one folder
  above the repo. Model card text updated for v2.
- `README.md` — stage 5 row, new "Training v2 on Colab" section, model card summary.

## Unchanged
- `04_model-architecture/01_main-chapter-code/model.py` (dropout is set to 0 from the training script).
- `train_colab.ipynb` and the Kaggle/local notebooks are kept as the v1 record.

## Tested
CPU smoke test with a tiny model and synthetic data: full run, resume after completion, and resume
from the middle (stage boundary) → final weights identical to an uninterrupted run. Not yet run on a
Colab GPU: run the notebook's smoke test first.
