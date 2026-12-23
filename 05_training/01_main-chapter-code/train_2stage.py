"""
TaxGPT / FinGPT-131M -- two-stage training for Colab (one Google account).

Why the old run produced gibberish:
  * 10.6M GST tokens is far too little text for a 131M model to learn English
    from scratch; ~9 passes over it = memorisation, not language.
  * ~8K tokens per optimizer step, no warmup, no LR decay.

What this script does instead:
  Stage 1  general English (FineWeb-Edu, from prepare_fineweb.py) with ~1 pass of GST mixed in
  Stage 2  "anneal": LR decays to ~0 while GST is raised to ~20% of the mix (~3 more passes)
           -> GST seen ~4 times total, never more.

Colab-safe:
  * Resumes automatically from <ckpt-dir>/last.pt (model, optimizer, scaler, step, all RNG
    state), so after a disconnect you just run the same command again.
  * Atomic saves every --save-every-min minutes, so a disconnect mid-save can't corrupt the
    checkpoint.
  * Data is copied once per session from Drive to the fast local disk.

Usage (Colab) -- or just open train_colab_v2.ipynb, which runs these for you:
  python train_2stage.py --prepare-gst                       # once, writes gst_train.bin/gst_val.bin to Drive
  python train_2stage.py --smoke-test                        # 2-3 min end-to-end check (incl. resume)
  python train_2stage.py                                     # real run; re-run the same line after a disconnect
"""
import argparse
import glob
import math
import os
import shutil
import sys
import time

import numpy as np

# Must be set before torch is imported: lets the CUDA caching allocator grow segments
# instead of fragmenting (fewer spurious OOMs at large micro-batches).
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch  # noqa: E402

# ----------------------------------------------------------------------------- args
p = argparse.ArgumentParser()
p.add_argument("--model-dir", default=os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "04_model-architecture", "01_main-chapter-code")))
p.add_argument("--drive-data-dir", default="/content/drive/MyDrive/taxgpt/data")
p.add_argument("--local-data-dir", default="/content/data")
p.add_argument("--ckpt-dir", default="/content/drive/MyDrive/taxgpt/checkpoints")
p.add_argument("--fineweb-glob", default="fineweb_edu/fineweb_train_*.npy")
p.add_argument("--fineweb-val", default="fineweb_edu/fineweb_val_0000.npy")
p.add_argument("--gst-train", default="gst_train.bin")
p.add_argument("--gst-val", default="gst_val.bin")
# token budget
p.add_argument("--stage1-tokens", type=float, default=1.5e9)
p.add_argument("--stage2-tokens", type=float, default=1.5e8)
p.add_argument("--gst-frac-stage1", type=float, default=0.007)   # ~1 pass of 10.6M over 1.5B
p.add_argument("--gst-frac-stage2", type=float, default=0.20)    # ~3 passes over 150M
p.add_argument("--max-gst-passes", type=float, default=4.0)
# optimisation
p.add_argument("--context-len", type=int, default=1024)
p.add_argument("--micro-bs", type=int, default=16)               # T4: 8 ; L4: 16 ; A100: 32
p.add_argument("--tokens-per-step", type=int, default=524288)    # 0.5M tokens per optimizer step
p.add_argument("--lr", type=float, default=6e-4)
p.add_argument("--final-lr-frac", type=float, default=0.02)
p.add_argument("--warmup-steps", type=int, default=300)
p.add_argument("--weight-decay", type=float, default=0.1)
p.add_argument("--dropout", type=float, default=0.0)             # plenty of fresh data now
p.add_argument("--compile", choices=["auto", "on", "off"], default="auto")
p.add_argument("--act-ckpt", action="store_true", help="activation checkpointing (only if OOM on T4)")
# logging / saving
p.add_argument("--eval-every", type=int, default=200)
p.add_argument("--eval-iters", type=int, default=20)
p.add_argument("--save-every-min", type=float, default=30)
p.add_argument("--snapshot-every", type=int, default=600,
               help="also keep a weights-only copy every N steps in <ckpt-dir>/snapshots (0 = off)")
p.add_argument("--seed", type=int, default=1337)
# modes
p.add_argument("--prepare-gst", action="store_true")
p.add_argument("--hf-repo", default="Tharun007/gst-rulings-corpus")
p.add_argument("--smoke-test", action="store_true")
p.add_argument("--model-override", default="", help="e.g. n_layers=2,d_model=128,n_heads=4 (testing only)")
args = p.parse_args()

EOT = 50256


# ----------------------------------------------------------------------------- GST prep
def prepare_gst():
    import pandas as pd
    import tiktoken
    from huggingface_hub import hf_hub_download

    enc = tiktoken.get_encoding("gpt2")
    os.makedirs(args.drive_data_dir, exist_ok=True)
    for split, fname, out in [("train", "data/train-00000-of-00001.parquet", args.gst_train),
                              ("val", "data/validation-00000-of-00001.parquet", args.gst_val)]:
        path = hf_hub_download(args.hf_repo, fname, repo_type="dataset")
        texts = pd.read_parquet(path)["text"].tolist()
        ids = []
        for t in texts:
            ids.append(EOT)                      # EOT marks doc start, same as prepare_fineweb.py
            ids.extend(enc.encode_ordinary(t))
        arr = np.asarray(ids, dtype=np.uint16)
        arr.tofile(os.path.join(args.drive_data_dir, out))
        print(f"GST {split}: {len(texts):,} docs -> {len(arr):,} tokens -> {out}")


if args.prepare_gst:
    prepare_gst()
    sys.exit(0)

# ----------------------------------------------------------------------------- smoke test overrides
if args.smoke_test:
    args.stage1_tokens, args.stage2_tokens = 6 * args.tokens_per_step / 64, 4 * args.tokens_per_step / 64
    args.tokens_per_step //= 64
    args.warmup_steps, args.eval_every, args.eval_iters = 2, 3, 2
    args.save_every_min = 0          # save at every eval
    args.snapshot_every = 3
    args.ckpt_dir = os.path.join(args.ckpt_dir, "smoke_test")
    args.max_gst_passes = 1e9        # tiny run, the pass guard is meaningless here

# ----------------------------------------------------------------------------- data
def local_copy(rel):
    """Copy a file from Drive to local disk once per session; Drive reads are slow."""
    src, dst = os.path.join(args.drive_data_dir, rel), os.path.join(args.local_data_dir, rel)
    if not os.path.exists(dst) or os.path.getsize(dst) != os.path.getsize(src):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        print(f"copying {rel} to local disk ...", flush=True)
        shutil.copy(src, dst + ".part")
        os.replace(dst + ".part", dst)
    return dst


def open_tokens(path):
    if path.endswith(".npy"):
        return np.load(path, mmap_mode="r")
    return np.memmap(path, dtype=np.uint16, mode="r")


fw_files = sorted(glob.glob(os.path.join(args.drive_data_dir, args.fineweb_glob)))
assert fw_files, f"No FineWeb shards found at {args.drive_data_dir}/{args.fineweb_glob}. Run prepare_fineweb.py first."
fw_train = [open_tokens(local_copy(os.path.relpath(f, args.drive_data_dir))) for f in fw_files]
fw_sizes = np.array([len(a) for a in fw_train], dtype=np.float64)
fw_val = open_tokens(local_copy(args.fineweb_val))
gst_train = open_tokens(local_copy(args.gst_train))
gst_val = open_tokens(local_copy(args.gst_val))

T = args.context_len
gst_tokens_seen = args.stage1_tokens * args.gst_frac_stage1 + args.stage2_tokens * args.gst_frac_stage2
gst_passes = gst_tokens_seen / len(gst_train)
print(f"FineWeb train: {fw_sizes.sum()/1e6:,.0f}M tokens in {len(fw_train)} shards | "
      f"GST train: {len(gst_train)/1e6:.1f}M tokens | planned GST passes: {gst_passes:.2f}")
assert gst_passes <= args.max_gst_passes, (
    f"Plan repeats GST {gst_passes:.1f}x (> {args.max_gst_passes}). Lower --gst-frac-stage1/2.")
fw_needed = args.stage1_tokens * (1 - args.gst_frac_stage1) + args.stage2_tokens * (1 - args.gst_frac_stage2)
if fw_needed > fw_sizes.sum() * 1.05:
    print(f"WARNING: plan needs {fw_needed/1e6:,.0f}M FineWeb tokens but only "
          f"{fw_sizes.sum()/1e6:,.0f}M are prepared -> some FineWeb repeats. "
          f"Raise TARGET_TOKENS in prepare_fineweb.py.")

rng = np.random.default_rng(args.seed)


def window(arr):
    i = int(rng.integers(0, len(arr) - T - 1))
    return np.asarray(arr[i:i + T + 1], dtype=np.int64)


def get_batch(split, gst_frac, bs):
    rows = []
    for _ in range(bs):
        if isinstance(split, str):
            if rng.random() < gst_frac:
                rows.append(window(gst_train))
            else:
                rows.append(window(fw_train[int(rng.choice(len(fw_train), p=fw_sizes / fw_sizes.sum()))]))
        else:
            rows.append(window(split))
    b = torch.from_numpy(np.stack(rows))
    x, y = b[:, :-1].contiguous(), b[:, 1:].contiguous()
    if device == "cuda":
        return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    return x.to(device), y.to(device)


# ----------------------------------------------------------------------------- model
sys.path.insert(0, args.model_dir)
from model import GPTConfig, GPTModel  # noqa: E402

device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(args.seed)
cfg_kwargs = dict(context_length=T, dropout=args.dropout)
for kv in filter(None, args.model_override.split(",")):
    k, v = kv.split("=")
    cfg_kwargs[k] = int(v)
cfg = GPTConfig(**cfg_kwargs)
model = GPTModel(cfg).to(device)
print(f"params: {model.num_params()/1e6:.1f}M | device: {device}"
      + (f" ({torch.cuda.get_device_name()})" if device == "cuda" else ""))

# bf16 only on Ampere or newer (A100, A10G, L4, L40S, H100: capability >= 8). Older GPUs such as
# the T4 (7.5) may report bf16 as "supported" through emulation, which is slow: use fp16 there.
use_bf16 = device == "cuda" and torch.cuda.get_device_capability()[0] >= 8
amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
use_amp = device == "cuda"
scaler = torch.amp.GradScaler("cuda", enabled=use_amp and not use_bf16)   # fp16 (T4) only
if device == "cuda":
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

decay = [p_ for p_ in model.parameters() if p_.dim() >= 2]
no_decay = [p_ for p_ in model.parameters() if p_.dim() < 2]
opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.weight_decay},
                         {"params": no_decay, "weight_decay": 0.0}],
                        lr=args.lr, betas=(0.9, 0.95), eps=1e-8,
                        fused=(device == "cuda"))

micro_tokens = args.micro_bs * T
accum = max(1, args.tokens_per_step // micro_tokens)
tokens_per_step = accum * micro_tokens
stage1_steps = int(args.stage1_tokens // tokens_per_step)
total_steps = stage1_steps + int(args.stage2_tokens // tokens_per_step)
print(f"micro_bs {args.micro_bs} x accum {accum} = {tokens_per_step:,} tokens/step | "
      f"stage1 {stage1_steps} steps, total {total_steps} steps | amp: "
      f"{'bf16' if use_bf16 else 'fp16' if use_amp else 'off'}")


def lr_at(step):
    """Warmup -> flat (stage 1) -> linear decay to final_lr_frac (stage 2 = anneal)."""
    if step < args.warmup_steps:
        return args.lr * (step + 1) / args.warmup_steps
    if step < stage1_steps:
        return args.lr
    frac = (step - stage1_steps) / max(1, total_steps - stage1_steps)
    return args.lr * (1 - frac * (1 - args.final_lr_frac))


# ----------------------------------------------------------------------------- checkpointing
os.makedirs(args.ckpt_dir, exist_ok=True)
LAST = os.path.join(args.ckpt_dir, "last.pt")


def save(path, step, history):
    tmp = path + ".tmp"
    torch.save({
        "model_state_dict": model.state_dict(),          # same key export_fingpt.py reads
        "optimizer_state_dict": opt.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "step": step,
        "history": history,
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state() if device == "cuda" else None,
        "np_rng": rng.bit_generator.state,
        "config": vars(cfg),
        "args": vars(args),
    }, tmp)
    os.replace(tmp, path)


start_step, history = 0, []
if os.path.exists(LAST):
    ck = torch.load(LAST, map_location=device, weights_only=False)  # our own file
    model.load_state_dict(ck["model_state_dict"])
    opt.load_state_dict(ck["optimizer_state_dict"])
    scaler.load_state_dict(ck["scaler_state_dict"])
    start_step, history = ck["step"], ck["history"]
    torch.set_rng_state(ck["torch_rng"].cpu())
    if device == "cuda" and ck["cuda_rng"] is not None:
        torch.cuda.set_rng_state(ck["cuda_rng"].cpu())
    rng.bit_generator.state = ck["np_rng"]
    print(f"RESUMED from step {start_step}/{total_steps}")
else:
    print("starting fresh")

raw_model = model
do_compile = args.compile == "on" or (args.compile == "auto" and use_bf16)
if do_compile:
    model = torch.compile(model)


# ----------------------------------------------------------------------------- eval
@torch.no_grad()
def evaluate():
    model.eval()
    out = {}
    for name, arr in [("val_fineweb", fw_val), ("val_gst", gst_val)]:
        losses = []
        for _ in range(args.eval_iters):
            x, y = get_batch(arr, 0, args.micro_bs)
            with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                _, loss = model(x, y)
            losses.append(loss.item())
        out[name] = float(np.mean(losses))
    model.train()
    return out


@torch.no_grad()
def samples():
    import tiktoken
    enc = tiktoken.get_encoding("gpt2")
    for prompt in ["The weather today is", "Input Tax Credit can be claimed when"]:
        idx = torch.tensor([enc.encode(prompt)], device=device)
        with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
            g = raw_model.generate(idx, max_new_tokens=40, temperature=0.8, top_k=50)
        print(f"   > {enc.decode(g[0].tolist())!r}")
    raw_model.train()


# ----------------------------------------------------------------------------- train
model.train()
last_save, t0 = time.time(), time.time()
for step in range(start_step, total_steps):
    stage = 1 if step < stage1_steps else 2
    gst_frac = args.gst_frac_stage1 if stage == 1 else args.gst_frac_stage2
    for g in opt.param_groups:
        g["lr"] = lr_at(step)

    opt.zero_grad(set_to_none=True)
    loss_acc = 0.0
    for _ in range(accum):
        x, y = get_batch("train", gst_frac, args.micro_bs)
        with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
            _, loss = model(x, y, use_activation_checkpointing=args.act_ckpt)
        loss = loss / accum
        loss_acc += loss.item()
        scaler.scale(loss).backward()
    scaler.unscale_(opt)
    gnorm = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0).item()
    scaler.step(opt)
    scaler.update()

    if step % 10 == 0:
        dt = time.time() - t0
        tps = tokens_per_step * 10 / dt if step > start_step else 0
        eta_h = (total_steps - step) * tokens_per_step / tps / 3600 if tps else float("nan")
        print(f"step {step:5d}/{total_steps} s{stage} | loss {loss_acc:.3f} | lr {lr_at(step):.2e} | "
              f"gnorm {gnorm:.2f} | {tps:,.0f} tok/s | ETA {eta_h:.1f}h", flush=True)
        t0 = time.time()

    done = step + 1
    is_last = done == total_steps
    if done % args.eval_every == 0 or done == stage1_steps or is_last:
        ev = evaluate()
        history.append({"step": done, **ev})
        print(f"== eval @ {done}: fineweb {ev['val_fineweb']:.3f} | gst {ev['val_gst']:.3f}", flush=True)
        samples()
        if time.time() - last_save > args.save_every_min * 60 or done == stage1_steps or is_last:
            save(LAST, done, history)
            last_save = time.time()
            print(f"   saved {LAST}", flush=True)
    if args.snapshot_every and done % args.snapshot_every == 0:
        snap_dir = os.path.join(args.ckpt_dir, "snapshots")
        os.makedirs(snap_dir, exist_ok=True)
        torch.save({"model_state_dict": raw_model.state_dict(), "step": done, "config": vars(cfg)},
                   os.path.join(snap_dir, f"step_{done:05d}.pt"))
    if done == stage1_steps:
        save(os.path.join(args.ckpt_dir, "stage1_end.pt"), done, history)
    if is_last:
        save(os.path.join(args.ckpt_dir, "final.pt"), done, history)
        print("DONE. final.pt is your model (export it with export_fingpt.py).")
