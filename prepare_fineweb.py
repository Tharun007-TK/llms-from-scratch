"""
Stage 1 data prep: stream FineWeb-Edu, tokenize with GPT-2 BPE, write uint16 shards.

pip install datasets tiktoken numpy tqdm
Run:  python prepare_fineweb.py
Output: data/fineweb_edu/fineweb_val_0000.npy, fineweb_train_0001.npy, ...
"""
import os
import multiprocessing as mp

import numpy as np
import tiktoken
from datasets import load_dataset

CONFIG = "sample-10BT"          # ~10B tokens available; we stop early at TARGET_TOKENS
TARGET_TOKENS = 1_500_000_000   # total incl. val. Start small (e.g. 50M) to test the pipeline.
VAL_TOKENS = 20_000_000         # first shard is validation
SHARD_TOKENS = 100_000_000
OUT_DIR = "data/fineweb_edu"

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

    with mp.Pool(max(1, (os.cpu_count() or 4) - 2)) as pool:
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
                    np.save(path, buf[:cap])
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
