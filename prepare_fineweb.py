"""
Stage 1 data prep: stream FineWeb-Edu, tokenize with GPT-2 BPE, write uint16 shards.

pip install datasets tiktoken numpy tqdm
Run:  python prepare_fineweb.py                                   # local, defaults below
      python prepare_fineweb.py --out-dir /content/drive/MyDrive/taxgpt/data/fineweb_edu   # Colab
Output: <out-dir>/fineweb_val_0000.npy, fineweb_train_0001.npy, ...

Default target is 1.7B tokens: train_2stage.py needs ~1.61B FineWeb tokens
(1.5B stage 1 + 150M stage 2, minus the GST share) plus 20M validation.
Shards are written atomically and never overwritten, so after a disconnect
you can simply re-run: finished shards stay intact (the stream is re-read from
the start, so the re-run still takes time).
"""
import argparse
import os
import multiprocessing as mp

import numpy as np
import tiktoken
from datasets import load_dataset

ap = argparse.ArgumentParser()
ap.add_argument("--out-dir", default="data/fineweb_edu")
ap.add_argument("--target-tokens", type=float, default=1.7e9,
                help="total incl. val. Use e.g. 5e7 to test the pipeline first.")
ap.add_argument("--config", default="sample-10BT")   # ~10B tokens available; we stop early
cli = ap.parse_args()

CONFIG = cli.config
TARGET_TOKENS = int(cli.target_tokens)
VAL_TOKENS = 20_000_000         # first shard is validation
SHARD_TOKENS = 100_000_000
OUT_DIR = cli.out_dir

enc = tiktoken.get_encoding("gpt2")
EOT = enc._special_tokens["<|endoftext|>"]


def tokenize(text: str) -> np.ndarray:
    toks = [EOT] + enc.encode_ordinary(text)   # EOT marks document start
    arr = np.asarray(toks)
    assert (arr >= 0).all() and (arr < 2**16).all()  # GPT-2 vocab is 50257, fits uint16
    return arr.astype(np.uint16)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    ds = load_dataset("HuggingFaceFW/fineweb-edu", name=CONFIG, split="train", streaming=True)

    shard_idx, pos, total = 0, 0, 0
    cap = VAL_TOKENS
    buf = np.empty(SHARD_TOKENS, dtype=np.uint16)
    texts = (d["text"] for d in ds)

    with mp.Pool(max(1, (os.cpu_count() or 2) - 1)) as pool:
        for toks in pool.imap(tokenize, texts, chunksize=16):
            i = 0
            while i < len(toks):
                take = min(cap - pos, len(toks) - i)
                buf[pos:pos + take] = toks[i:i + take]
                pos += take
                i += take
                if pos == cap:
                    split = "val" if shard_idx == 0 else "train"
                    path = f"{OUT_DIR}/fineweb_{split}_{shard_idx:04d}.npy"
                    if os.path.exists(path):
                        print(f"exists, skipping write: {path}", flush=True)
                    else:
                        np.save(path + ".tmp.npy", buf[:cap])
                        os.replace(path + ".tmp.npy", path)
                    total += cap
                    print(f"wrote {path}  total={total/1e6:.0f}M tokens", flush=True)
                    shard_idx += 1
                    pos = 0
                    cap = SHARD_TOKENS
                    if total >= TARGET_TOKENS:
                        return
    # last partial shard is dropped on purpose


if __name__ == "__main__":
    main()
