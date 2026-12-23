# FinGPT-131M: Training a GST/Tax LLM from Scratch

A decoder-only transformer (131M parameters) trained from scratch on Indian
GST regulatory text — Advance Authority Rulings, CGST circulars, and India Code acts.
Built to understand the full pipeline from raw web scraping through HF Hub publication.

**Trained model:** [Tharun007/FinGPT-131M](https://huggingface.co/Tharun007/FinGPT-131M)  
**Training corpus:** [Tharun007/gst-rulings-corpus](https://huggingface.co/datasets/Tharun007/gst-rulings-corpus)

---

## Architecture

> Full standalone diagram → [`architecture_diagram.md`](architecture_diagram.md)

```mermaid
flowchart LR
    classDef io   fill:#ffffff,stroke:#6c757d,stroke-width:1.5px,color:#212529,font-style:italic
    classDef emb  fill:#d4edda,stroke:#28a745,stroke-width:1.5px,color:#155724
    classDef drop fill:#fff3cd,stroke:#ffc107,stroke-width:1.5px,color:#856404
    classDef ln   fill:#fff3cd,stroke:#ffc107,stroke-width:1.5px,color:#856404
    classDef attn fill:#cce5ff,stroke:#004085,stroke-width:1.5px,color:#004085
    classDef ffn  fill:#f8d7da,stroke:#721c24,stroke-width:1.5px,color:#721c24
    classDef proj fill:#d4edda,stroke:#28a745,stroke-width:1.5px,color:#155724
    classDef add  fill:#e2e3e5,stroke:#6c757d,stroke-width:1px,color:#212529

    T(["TaxGPT-131M — Decoder-Only Transformer\n~131.3M params | 13 layers | 768 hidden | 12 heads | ctx 1024 | vocab 50257"])

    IN["Input Token Indices\n(Batch x Sequence)"]:::io

    subgraph EMB["  Embedding Layer  "]
        direction TB
        TE["Token Embedding\nvocab=50257 -> emb=768"]:::emb
        PE["Positional Embedding\nctx=1024 -> emb=768"]:::emb
        EADD(("+")):::add
        DE["Dropout  p=0.2"]:::drop
    end

    subgraph TRF["  Transformer Block  x13  Pre-LayerNorm  "]
        direction TB
        LN1["LayerNorm\nemb=768"]:::ln
        MHA["Multi-Head Causal Attention\nn_heads=12 head_dim=64"]:::attn
        AADD(("+")):::add
        LN2["LayerNorm\nemb=768"]:::ln
        FFN["Feed-Forward Network\nLinear 768->3072 GELU Linear 3072->768"]:::ffn
        FADD(("+")):::add
    end

    FLN["Final LayerNorm\nemb=768"]:::ln
    OP["Output Projection\nLinear 768->50257\nWeight-tied with Token Embedding"]:::proj
    OUT["Logits\n(Batch x Sequence x 50257)"]:::io

    T ~~~ IN
    IN --> TE
    IN -.->|positional indices| PE
    TE --> EADD
    PE --> EADD
    EADD --> DE
    DE --> LN1
    LN1 --> MHA
    MHA --> AADD
    LN1 -.->|residual| AADD
    AADD --> LN2
    LN2 --> FFN
    FFN --> FADD
    AADD -.->|residual| FADD
    FADD -->|loop x13| FLN
    FLN --> OP
    OP --> OUT
```

---

## Project Structure

| Stage | Folder | What It Does |
|---|---|---|
| 1 | [`01_data-collection/`](01_data-collection/) | Scrapers for gstcouncil.gov.in Advance Authority Rulings (PDFs, 3,071 records across 308 pages) and India Code acts/circulars/notifications. Each scraper locates table columns by header text, not fixed index, and handles resumable pagination. |
| 2 | [`02_corpus-extraction/`](02_corpus-extraction/) | Five-stage pipeline (extract → clean → dedup → tokenize → split) that turns raw PDFs/HTML into a stratified train/val JSONL corpus. Deduplication uses minhash; split is whole-document to avoid token leakage. |
| 3 | [`03_dataset-publishing/`](03_dataset-publishing/) | Packs the JSONL corpus into fixed-length token sequences (context_length=1024) using GPT-2 BPE and publishes a per-document HuggingFace `DatasetDict` to the Hub for reuse and inspection. |
| 4 | [`04_model-architecture/`](04_model-architecture/) | Decoder-only GPT-2-style transformer: 13 layers, 768 hidden, 12 heads, ~131.3M parameters. Uses `scaled_dot_product_attention` (causal), GELU activation, weight-tied embeddings, and pre-norm LayerNorm. One layer deeper than GPT-2 small to hit the 130M target. |
| 5 | [`05_training/`](05_training/) | **v2 (current):** `train_2stage.py` + `train_colab_v2.ipynb` — FineWeb-Edu English pretraining (1.5B tokens) then a GST anneal stage (150M tokens, GST 20%, LR decays to ~0); GST seen ≤4×; 0.5M tokens/step via gradient accumulation; bf16/fp16 auto; exact resume after Colab disconnects. **v1 (legacy):** `train_colab.ipynb` — GST-only, 8 sequences/step, val_loss 2.7641 at step 11,250 on Kaggle T4, but generated gibberish (see below). |
| 6 | [`06_export-to-huggingface/`](06_export-to-huggingface/) | Converts the raw PyTorch checkpoint to a `PreTrainedModel` subclass (`FinGPTForCausalLM`) with a custom config class (`FinGPTConfig`), exports to `safetensors`, tests generation locally, and uploads to the HF Hub. See the bonus debugging postmortem for the tied-weight export bug. |
| 7 | [`07_evaluation/`](07_evaluation/) | Qualitative generation test across 10 prompts (in-domain GST/tax text at multiple temperatures + two off-domain controls) to check coherence, repetition, and domain specificity. |

---

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Generate text with the trained model
from transformers import AutoTokenizer
from fingpt-131m-project.06_export-to-huggingface.01_main-chapter-code.configuration_fingpt import FinGPTConfig
from fingpt-131m-project.06_export-to-huggingface.01_main-chapter-code.modeling_fingpt import FinGPTForCausalLM
import torch

model = FinGPTForCausalLM.from_pretrained("Tharun007/FinGPT-131M", trust_remote_code=True)
tokenizer = AutoTokenizer.from_pretrained("openai-community/gpt2")

inputs = tokenizer("Input Tax Credit can be claimed when", return_tensors="pt")
with torch.no_grad():
    out = model.generate(**inputs, max_new_tokens=80, do_sample=True, temperature=0.8, top_k=50)
print(tokenizer.decode(out[0], skip_special_tokens=True))
```

---

## Training v2 on Colab (fixes the gibberish)

**Why v1 generated gibberish:** a 131M model trained only on ~10.6M GST tokens can't learn English —
v1 went through that corpus ~9 times (memorisation), with only ~8K tokens per optimizer step and no
warmup or LR decay.

**v2 recipe** (`05_training/01_main-chapter-code/train_2stage.py`):

| | Stage 1 | Stage 2 (anneal) |
|---|---|---|
| Tokens | 1.5B | 150M |
| Mix | FineWeb-Edu + 0.7% GST (~1 GST pass) | 80% FineWeb-Edu + 20% GST (~3 GST passes) |
| Learning rate | warmup → flat 6e-4 | linear decay to ~1.2e-5 |

Everything else: 0.5M tokens per step, AdamW (β 0.9/0.95, wd 0.1), grad clip 1.0, dropout 0,
bf16 on A100/L4, fp16 + GradScaler on T4, `torch.compile` when bf16 is available.

**How to run** — one Google account, everything on Drive:

1. Unzip this project to `MyDrive/taxgpt/llms-from-scratch-main`.
2. Open `05_training/01_main-chapter-code/train_colab_v2.ipynb` in Colab and run it top to bottom:
   FineWeb data (CPU) → GST data (CPU) → smoke test + resume check (T4) → full run (A100/L4) → export + test.
3. After any disconnect, reconnect and run the cells again — training prints `RESUMED from step N`
   and continues exactly (tested: an interrupted + resumed run ends with bit-identical weights).

Drive usage: ~3.4 GB data + ~1.6 GB per full checkpoint (`last.pt`, `stage1_end.pt`, `final.pt`)
+ ~0.5 GB per rollback snapshot (`snapshots/`, every 600 steps) ≈ 12 GB.

Note: Colab's terms don't allow using several accounts to get around usage limits, so the pipeline is
designed around one account plus resume, not account rotation.

---

## Training on AWS

`05_training/01_main-chapter-code/train_aws.ipynb` runs the same `train_2stage.py` pipeline on an EC2
**g6e.xlarge** (1× L40S 48 GB) with the AWS Deep Learning AMI (PyTorch, Ubuntu), opened in Jupyter over an SSH tunnel:
`ssh -i key.pem -L 8888:localhost:8888 ubuntu@<ip>`.

- Data and checkpoints live on EBS (`/home/ubuntu/taxgpt/data`, `/home/ubuntu/taxgpt/checkpoints`); the data is copied
  to the instance's NVMe disk (`/opt/dlami/nvme`) for training when it's available.
- The full run starts in the background with `nohup` (log: `checkpoints/train.log`), so it keeps going if the browser,
  tunnel or kernel dies. After a reconnect, run the notebook's Setup and Monitoring cells.
- Optional S3 backup (`S3_URI`, using the instance's IAM role, no access keys): `aws s3 sync` every 30 min and at the end,
  plus a restore cell for a fresh instance.
- `AUTO_SHUTDOWN = True` stops (not terminates) the instance after a successful run, never after a crash.
  Otherwise, stop the instance yourself when you're done.

---

## Data

Raw PDFs and processed JSONL files are **not tracked** in this repo (see `.gitignore`) —
they are large and reproducible from the pipeline. See [`data/README.md`](data/README.md)
for instructions to regenerate locally, or use the published HF dataset directly.

---

## Model Card Summary

| Property | Value |
|---|---|
| Parameters | ~131.3M |
| Architecture | Decoder-only transformer (GPT-2 style) |
| Layers / Heads / Hidden | 13 / 12 / 768 |
| Context length | 1,024 tokens |
| Tokenizer | GPT-2 BPE (50,257 vocab) |
| Training data | GST Advance Rulings + India Code acts/circulars |
| Training data | v2: FineWeb-Edu (1.5B tokens) + GST corpus (≤4 passes) |
| v1 best val loss | 2.7641 (step 11,250, GST-only — generated gibberish) |
| Training hardware | v1: Kaggle T4 (FP16) · v2: Colab A100/L4 (bf16) |
