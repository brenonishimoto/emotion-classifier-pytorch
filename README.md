# `emotion-classifier-pytorch`

A modular, reproducible multi-class text emotion classification project (**6 emotion classes**) comparing **Deep Learning from scratch in pure PyTorch (`EmotionBiLSTM`)** against **Transfer Learning with Hugging Face (`distilbert-base-uncased`)** on the [`dair-ai/emotion`](https://huggingface.co/datasets/dair-ai/emotion) dataset.

Beyond delivering strong accuracy, this repository is designed as a **clean ML engineering reference**: every core decision—from data leakage prevention and dynamic padding to gradient clipping, mixed-precision fine-tuning on 4 GB VRAM, CUDA-synchronized latency benchmarking, and error analysis—is implemented in modular Python code (no core logic trapped in notebooks) and explained below.

---

## Table of Contents

1. [Project Goal & Controlled Experiment Design](#1-project-goal--controlled-experiment-design)
2. [Dataset & Why Class Imbalance Drives Our Metrics](#2-dataset--why-class-imbalance-drives-our-metrics)
3. [Data Pipeline & Leakage Prevention](#3-data-pipeline--leakage-prevention)
4. [Model 1: From-Scratch `EmotionBiLSTM` (Pure PyTorch)](#4-model-1-from-scratch-emotionbilstm-pure-pytorch)
5. [Model 2: Fine-Tuned `distilbert-base-uncased` (4 GB VRAM Friendly)](#5-model-2-fine-tuned-distilbert-base-uncased-4-gb-vram-friendly)
6. [Benchmark Results & Error Analysis](#6-benchmark-results--error-analysis)
7. [Production Trade-Offs: Which Model Should You Ship?](#7-production-trade-offs-which-model-should-you-ship)
8. [Engineering & Quality Practices](#8-engineering--quality-practices)
9. [Repository Structure](#9-repository-structure)
10. [Quickstart Guide](#10-quickstart-guide)

---

## 1. Project Goal & Controlled Experiment Design

When comparing a custom neural architecture against a pretrained Transformer, sloppy comparisons often mix multiple variables (different splits, different losses, uncalibrated evaluation). To make this benchmark scientifically fair, both models share:

- **Identical official dataset splits** from `dair-ai/emotion` (`train`, `validation`, `test`).
- **The same loss function** (`nn.CrossEntropyLoss()`, unweighted), isolating the effect of model architecture and pretrained representations from class-reweighting tricks.
- **The same primary selection metric** (**Macro F1-score** on `validation`).
- **The same evaluation harness and hardware** (`NVIDIA GeForce RTX 3050 Laptop GPU, 4 GB VRAM`, fixed random seed `42`).

---

## 2. Dataset & Why Class Imbalance Drives Our Metrics

The `dair-ai/emotion` dataset contains 20,000 short English social-media messages labeled with 6 emotions:

| Split | `sadness` (0) | `joy` (1) | `love` (2) | `anger` (3) | `fear` (4) | `surprise` (5) | Total |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`train`** | 4,666 (29.2%) | 5,362 (33.5%) | 1,304 (8.2%) | 2,159 (13.5%) | 1,937 (12.1%) | 572 (3.6%) | **16,000** |
| **`validation`** | 550 (27.5%) | 704 (35.2%) | 178 (8.9%) | 275 (13.8%) | 212 (10.6%) | 81 (4.1%) | **2,000** |
| **`test`** | 581 (29.1%) | 695 (34.8%) | 159 (8.0%) | 275 (13.8%) | 224 (11.2%) | 66 (3.3%) | **2,000** |

### Why Macro F1 Instead of Accuracy Alone?

Notice the strong class imbalance: `joy` and `sadness` together represent **over 62%** of all samples, whereas `surprise` accounts for only **3.3%–3.6%**.

- **Accuracy** treats every sample equally, so a model can ignore `surprise` completely and still score above 96% in theory.
- **Macro F1** computes the F1-score independently for each class and averages them with equal weight ($\frac{1}{6}$ each). Poor recall or precision on `love` or `surprise` immediately drags Macro F1 down.

Therefore, we monitor **Macro F1** for early stopping, best-checkpoint selection, and primary model comparison, while reporting **Accuracy**, **Weighted F1**, **per-class F1**, and full **6×6 confusion matrices** for complete transparency.

---

## 3. Data Pipeline & Leakage Prevention

Implemented in [`src/data/dataset.py`](src/data/dataset.py), the data pipeline enforces several production-grade safeguards:

1. **Strict Featurization Ordering (Zero Data Leakage):**
   - The custom `Vocabulary` is fitted **exclusively on `train` texts** (`min_freq=2`, `max_size=20,000`), yielding `7,401` tokens out of `15,212` unique raw words.
   - Words appearing only in `validation` or `test` are never added to the vocabulary and map to `<UNK>` at evaluation time. Sorting tokens by `(-frequency, alphabetical_order)` guarantees 100% deterministic token IDs across runs.
2. **Data Integrity Checks:**
   - Every split is validated on load for `None`, non-string, empty/whitespace-only texts, and out-of-range labels (`0..5`), logging both row counts and class distributions.
3. **Corpus-Aligned Tokenization (Preventing Train–Inference Skew):**
   - `dair-ai/emotion` tweets strip apostrophes from contractions (e.g., `im`, `didnt`, `dont`).
   - Our `tokenize()` function lowercases text, strips straight/curly apostrophes, and extracts `[a-z0-9]+` tokens. Without this normalization, real user sentences passed to the CLI (such as `"I'm happy, didn't expect this!"`) would split into unseen tokens and degrade BiLSTM predictions.
4. **Reserved Special Tokens & Empty-Input Guard:**
   - `<PAD> = 0` (padding) and `<UNK> = 1` (out-of-vocabulary).
   - If an input contains only punctuation/emojis (e.g., `"!!!"`), `Vocabulary.encode()` returns `[<UNK>]` so every sequence has length $\ge 1$, preventing runtime crashes in `pack_padded_sequence`.
5. **Dynamic Batch Padding (`collate_scratch_batch`):**
   - Instead of padding every sentence statically to `max_len=128` (wasting compute on short tweets), each batch is padded dynamically only to the length of the **longest sentence in that batch**, returning `{"input_ids": (B, T), "lengths": (B,), "labels": (B,)}`.

---

## 4. Model 1: From-Scratch `EmotionBiLSTM` (Pure PyTorch)

Implemented in [`src/models/scratch_net.py`](src/models/scratch_net.py) and trained via a hand-written loop in [`src/models/train_scratch.py`](src/models/train_scratch.py).

### 4.1. Architecture & Tensor Flow

```text
input_ids: (B, T) + lengths: (B,)
   │
   ▼
nn.Embedding(vocab_size=7401, embed_dim=128, padding_idx=0)   -> (B, T, 128)
   │
   ▼
Dropout(p=0.3)
   │
   ▼
pack_padded_sequence -> 2-Layer BiLSTM (hidden_dim=128)       -> (B, T, 256)
-> pad_packed_sequence                                           [128 fwd + 128 bwd]
   │
   ├──▶ Masked Mean Pooling (ignores <PAD>)                   -> (B, 256)
   │
   └──▶ Masked Max Pooling  (ignores <PAD>)                   -> (B, 256)
   │
   ▼
Concatenate [mean_pool, max_pool]                             -> (B, 512)
   │
   ▼
Dropout(p=0.3) -> nn.Linear(512, 6)                           -> logits: (B, 6)
```

### 4.2. Key Architectural Decisions Explained

- **Why `padding_idx=0` in `nn.Embedding`?**
  Freezes row `0` (`<PAD>`) at the zero vector and prevents gradients from ever updating it.
- **Why `pack_padded_sequence` + `pad_packed_sequence`?**
  In a bidirectional LSTM, the backward pass reads sequences from right to left. Without packing, the backward pass would start by reading trailing `<PAD>` tokens and pollute hidden states. Packing tells PyTorch's cuDNN LSTM kernel to stop processing each sequence at its true length.
- **Why Masked `Mean + Max` Pooling Instead of Just the Final Hidden State?**
  Relying solely on the last hidden state compresses the entire sentence into one vector and tends to over-emphasize words near sequence boundaries. Combining two masked pooling views works substantially better on text classification:
  - **Masked Mean Pooling** averages hidden states over valid tokens only (dividing by actual token count, not padded length `T`), capturing global sentence tone.
  - **Masked Max Pooling** fills `<PAD>` positions with `torch.finfo(outputs.dtype).min` and takes the element-wise maximum across time, acting as a keyword detector for high-salience emotional triggers (e.g., `"terrified"`, `"ecstatic"`, `"furious"`).
- **Why Return Raw Logits (No `Softmax` in `forward`)?**
  `nn.CrossEntropyLoss` internally fuses `LogSoftmax` and `NLLLoss` using the numerically stable LogSumExp trick. Applying `Softmax` beforehand would hurt gradient stability and cause double normalization.

### 4.3. Anatomy of the Manual PyTorch Training Loop

Rather than delegating to a high-level trainer, [`src/models/train_scratch.py`](src/models/train_scratch.py) implements every step explicitly:

1. `model.train()` enables `Dropout` during training; `model.eval()` + `with torch.no_grad():` disables `Dropout` and turns off autograd during validation (saving memory and speeding up evaluation).
2. Inside each training step:
   - `optimizer.zero_grad()` clears accumulated gradients from the previous batch.
   - `logits = model(input_ids, lengths)` runs the forward pass.
   - `loss = criterion(logits, labels)` computes standard multi-class cross-entropy.
   - `loss.backward()` computes gradients via backpropagation through time (BPTT).
   - `torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)` prevents **exploding gradients**, a classic failure mode in recurrent networks.
   - `optimizer.step()` updates weights with **AdamW** (`lr=1e-3`, decoupled `weight_decay=1e-4`).
3. **Learning-Rate Scheduling & Early Stopping:**
   - `ReduceLROnPlateau(mode="max", factor=0.5, patience=2)` halves the learning rate if validation Macro F1 plateaus.
   - **Early stopping** (`patience=4`) saves `models/scratch/best_model.pt` whenever validation Macro F1 reaches a new high (peaking at **epoch 13/15** with `val_macro_f1 = 0.9183` and `val_acc = 0.9385`).

---

## 5. Model 2: Fine-Tuned `distilbert-base-uncased` (4 GB VRAM Friendly)

Implemented in [`src/models/train_transformer.py`](src/models/train_transformer.py) using Hugging Face `transformers` (`AutoTokenizer`, `AutoModelForSequenceClassification`, `Trainer`).

### 5.1. Why Transfer Learning?

`distilbert-base-uncased` (66.96M parameters, 6 Transformer encoder layers) is distilled from BERT-base, retaining ~97% of BERT's language understanding while running ~60% faster and using 40% fewer parameters. Unlike our from-scratch model, it brings:

- **Pretrained contextual semantics** learned from BookCorpus and English Wikipedia.
- **WordPiece subword tokenization (`30,522` tokens)**, which decomposes rare or unseen words into meaningful subwords (e.g., `"overwhelmed"` → `"over"`, `"##whelmed"`), drastically reducing out-of-vocabulary (`<UNK>`) blind spots.

### 5.2. Engineering for 4 GB VRAM GPUs

Training Transformers on entry-level GPUs (such as an RTX 3050 Laptop with 4 GB VRAM) requires careful memory budgeting:

- **Mixed Precision (`fp16=True` on CUDA):** stores activations and computes forward/backward passes in 16-bit floating point while keeping FP32 master weights, nearly halving VRAM usage and accelerating matrix multiplications on Tensor Cores.
- **Gradient Accumulation (`per_device_train_batch_size=16`, `gradient_accumulation_steps=2`):** computes gradients over two micro-batches of 16 before running one optimizer step—achieving the gradient stability of **effective batch size 32** within a batch-16 VRAM footprint.
- **Bounded Sequence Length (`max_length=128`) & Tensor Core Alignment (`pad_to_multiple_of=8`):** `dair-ai/emotion` tweets are short, so `128` avoids truncation while bounding self-attention's $O(T^2)$ memory cost; padding to multiples of 8 maximizes FP16 Tensor Core throughput.
- **Clean Inference-Only Export:** intermediate `Trainer` checkpoints (which store Adam optimizer states and inflate disk size by ~3×) are stored in a temporary subdirectory and cleaned up after exporting the final model weights (`model.safetensors`) and tokenizer to `models/transformer/`.

### 5.3. Hyperparameter Iteration (Empirical Convergence Check)

An initial run with `epochs=3, lr=2e-5` finished with a still-high training loss (`0.2195`) and `val_macro_f1 = 0.9109` (`test_macro_f1 = 0.8741`), signaling slight under-convergence for effective batch size 32. Adjusting to **`epochs=4, lr=3e-5`** (with linear warmup `warmup_ratio=0.1` and `weight_decay=0.01`) lowered `eval_loss` from `0.1482` to **`0.1329`**, raised `val_macro_f1` to **`0.9195`** (`val_acc = 0.9435`), and lifted `test_macro_f1` to **`0.8804`**.

---

## 6. Benchmark Results & Error Analysis

All metrics below were measured on the **official 2,000-sample `test` split** using [`src/evaluation/evaluate.py`](src/evaluation/evaluate.py) on an **NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM)** and persisted in [`reports/metrics.json`](reports/metrics.json).

### 6.1. Overall Model Comparison

| Metric | `EmotionBiLSTM` (PyTorch from Scratch) | `distilbert-base-uncased` (Transfer Learning) | Delta / Ratio (DistilBERT vs. BiLSTM) |
| :--- | :---: | :---: | :---: |
| **Macro F1-score** *(primary)* | `0.8781` | **`0.8804`** | **`+0.0023`** |
| **Accuracy** | **`0.9265`** (92.65%) | `0.9250` (92.50%) | `-0.0015` |
| **Weighted F1-score** | **`0.9258`** | `0.9250` | `-0.0008` |
| **Mean Latency (`batch=1`, GPU)** | **`6.25 ms`** / sample | `7.93 ms` / sample | `1.27×` slower |
| **P50 / P95 Latency (`batch=1`, GPU)** | **`5.91 ms` / `9.43 ms`** | `8.05 ms` / `10.70 ms` | `1.36×` / `1.13×` |
| **Parameters** | **`1.61 M`** (`1,609,862`) | `66.96 M` (`66,958,086`) | `41.59×` larger |
| **Artifact Disk Size** | **`6.28 MB`** | `256.12 MB` | `40.78×` larger |
| **Training Time (RTX 3050 4 GB)** | **`185.8 s`** (15 epochs) | `273.0 s` (4 epochs, FP16) | `1.47×` longer |

> **Why Latency Benchmarking Requires Warmup & `torch.cuda.synchronize()`:**
> PyTorch CUDA operations execute **asynchronously**—returning control to Python before the GPU finishes computing. In [`measure_inference_latency()`](src/evaluation/evaluate.py), we run **20 warmup passes** (to exclude one-time CUDA kernel initialization/caching) and call `torch.cuda.synchronize()` immediately before and after each single-sample end-to-end prediction (tokenization + tensor transfer + forward pass) across 200 test samples.

### 6.2. Per-Class F1-Score Breakdown

| Class | Test Support | `EmotionBiLSTM` F1 | `DistilBERT` F1 | Delta |
| :--- | :---: | :---: | :---: | :---: |
| `sadness` | 581 | **0.9689** | 0.9648 | `-0.0041` |
| `joy` | 695 | 0.9425 | **0.9441** | `+0.0016` |
| `love` *(minority)* | 159 | 0.8257 | **0.8278** | `+0.0021` |
| `anger` | 275 | **0.9242** | 0.9217 | `-0.0025` |
| `fear` | 224 | **0.8996** | 0.8923 | `-0.0073` |
| `surprise` *(rarest)* | 66 | 0.7080 | **0.7317** | **`+0.0237`** |

### 6.3. Confusion Matrices (`test`, 2,000 samples)

Rows = true label, columns = predicted label.

<details>
<summary><strong>EmotionBiLSTM (PyTorch from scratch) — Confusion Matrix</strong></summary>

| True \ Pred | `sadness` | `joy` | `love` | `anger` | `fear` | `surprise` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`sadness`** | **560** | 6 | 0 | 11 | 4 | 0 |
| **`joy`** | 0 | **656** | 33 | 4 | 1 | 1 |
| **`love`** | 0 | 24 | **135** | 0 | 0 | 0 |
| **`anger`** | 9 | 5 | 0 | **256** | 5 | 0 |
| **`fear`** | 4 | 0 | 0 | 8 | **206** | 6 |
| **`surprise`** | 2 | 6 | 0 | 0 | 18 | **40** |

</details>

<details>
<summary><strong>DistilBERT (Transfer Learning) — Confusion Matrix</strong></summary>

| True \ Pred | `sadness` | `joy` | `love` | `anger` | `fear` | `surprise` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`sadness`** | **562** | 5 | 0 | 7 | 7 | 0 |
| **`joy`** | 0 | **650** | 35 | 4 | 0 | 6 |
| **`love`** | 0 | 20 | **137** | 2 | 0 | 0 |
| **`anger`** | 13 | 3 | 0 | **253** | 6 | 0 |
| **`fear`** | 7 | 0 | 0 | 8 | **203** | 6 |
| **`surprise`** | 2 | 4 | 0 | 0 | 15 | **45** |

</details>

### 6.4. Key Analytical Takeaways

1. **Transfer Learning shines on scarce classes & out-of-distribution text:**
   On the rarest class (`surprise`, only 66 test samples), DistilBERT achieves **+2.37 pp F1** (`0.7317` vs. `0.7080`), correctly classifying `45/66` vs. `40/66` for BiLSTM, and also edges out BiLSTM on `love` (`0.8278` vs. `0.8257`). Pretrained semantics also yield much sharper probability calibration on fresh user sentences outside the corpus.
2. **A well-engineered BiLSTM is surprisingly competitive on short, lexically clear corpora:**
   Because `dair-ai/emotion` tweets are short and contain strong explicit emotion words, our 1.61M-parameter BiLSTM with packed sequences and masked `mean + max` pooling achieves **92.65% accuracy** and **0.8781 Macro F1**—nearly matching a 67M-parameter Transformer at **2.4% of the disk footprint**.
3. **Semantically natural confusion boundaries:**
   In both models, the two dominant error clusters reflect genuine emotional overlap in language:
   - **`joy` ↔ `love`** (57 errors in BiLSTM; 55 in DistilBERT) — positive affection and happiness frequently co-occur.
   - **`surprise` → `fear`** (18/66 in BiLSTM; 15/66 in DistilBERT) — shock and disbelief often share vocabulary with anxiety/fear.

---

## 7. Production Trade-Offs: Which Model Should You Ship?

| Deployment Scenario | Recommended Model | Why |
| :--- | :--- | :--- |
| **Edge devices, CPU-only microservices, or tight memory/cost budgets** | **`EmotionBiLSTM`** | `6.28 MB` on disk, `1.61 M` params, lower latency (especially on CPU where Transformers slow down sharply), strong 92.65% accuracy on in-domain text. |
| **General user-generated text, rare-class sensitivity, or frequent unseen slang/vocabulary** | **`DistilBERT`** | Higher Macro F1 (`0.8804`), stronger recall on minority emotions (`+2.37 pp` on `surprise`), WordPiece subword robustness against `<UNK>`, better probability calibration. |
| **High-throughput batch GPU serving** | **`DistilBERT` (FP16 / ONNX / TensorRT)** | Transformer self-attention parallelizes heavily across large batches on GPU, amortizing per-sample latency. |

---

## 8. Engineering & Quality Practices

- **Reproducibility ([`src/utils.py`](src/utils.py)):** fixes seeds across Python (`random`, `PYTHONHASHSEED`), NumPy, PyTorch CPU/CUDA, cuDNN (`deterministic=True`, `benchmark=False`), and DataLoader shuffling (`torch.Generator`). Automatically selects `cuda` or `cpu`.
- **Structured Logging:** uses Python's standard `logging` module everywhere (zero `print()` statements).
- **Clean Git Hygiene ([`.gitignore`](.gitignore)):** ignores heavy checkpoints (`*.pt`, `*.bin`, `*.safetensors`, `models/`), virtual environments, and caches—versioning only source code, tests, documentation, and [`reports/metrics.json`](reports/metrics.json).
- **Offline Unit Testing (`pytest`) & Linting (`ruff`):**
  - [`tests/test_data.py`](tests/test_data.py) — validates tokenization, deterministic vocabulary construction, zero train/val/test leakage, dynamic padding, and JSON serialization.
  - [`tests/test_scratch_net.py`](tests/test_scratch_net.py) — validates output tensor shapes, **exact invariance to trailing `<PAD>` tokens**, all-pad safety (zero `NaN`s), and gradient flow during backpropagation.
  - [`tests/test_inference.py`](tests/test_inference.py) — tests end-to-end prediction pipelines using temporary dummy checkpoints (`tmp_path`) and offline stubs (zero network/GPU dependency in CI).

---

## 9. Repository Structure

```text
emotion-classifier-pytorch/
├── .gitignore
├── LICENSE
├── README.md
├── requirements.txt
├── reports/
│   └── metrics.json                # Versioned real benchmark results
├── src/
│   ├── __init__.py
│   ├── utils.py                    # Seeding, CUDA/CPU detection, logging, label maps
│   ├── inference.py                # CLI & programmatic predictor (--model scratch|transformer)
│   ├── data/
│   │   ├── __init__.py
│   │   └── dataset.py              # dair-ai/emotion loader, Vocabulary, Dataset, DataLoaders
│   ├── models/
│   │   ├── __init__.py
│   │   ├── scratch_net.py          # EmotionBiLSTM (nn.Module)
│   │   ├── train_scratch.py        # Manual PyTorch training loop + early stopping
│   │   └── train_transformer.py    # DistilBERT fine-tuning (FP16, 4 GB VRAM friendly)
│   └── evaluation/
│       ├── __init__.py
│       └── evaluate.py             # Unified test-set benchmark & latency -> metrics.json
└── tests/
    ├── __init__.py
    ├── test_data.py
    ├── test_scratch_net.py
    └── test_inference.py
```

---

## 10. Quickstart Guide

### 10.1. Environment Setup (Python 3.11+)

```bash
python -m venv .venv
```

Activate the virtual environment:
- **Windows (PowerShell):** `.\.venv\Scripts\Activate.ps1`
- **Linux / macOS:** `source .venv/bin/activate`

Install dependencies (install CUDA PyTorch first if you have an NVIDIA GPU):

```bash
# Optional — NVIDIA GPU (CUDA 12.4):
pip install torch --index-url https://download.pytorch.org/whl/cu124

# Project dependencies:
pip install -r requirements.txt
```

### 10.2. Train Both Models

```bash
# 1. From-scratch PyTorch BiLSTM (manual training loop)
python -m src.models.train_scratch

# 2. Fine-tuned DistilBERT (FP16 + gradient accumulation for 4 GB VRAM)
python -m src.models.train_transformer
```

### 10.3. Run Comparative Test-Set Evaluation

```bash
python -m src.evaluation.evaluate
```

This evaluates both saved checkpoints on the official 2,000-sample `test` split and writes [`reports/metrics.json`](reports/metrics.json).

### 10.4. Run Single-Sentence Inference via CLI

```bash
# PyTorch from-scratch BiLSTM
python -m src.inference --model scratch --text "I am terrified of losing everything I worked for."

# Fine-tuned DistilBERT
python -m src.inference --model transformer --text "I am terrified of losing everything I worked for."
```

Example outputs:

```text
# --model scratch
Model     : scratch (models\scratch)
Input     : I am terrified of losing everything I worked for.
Prediction: fear (confidence=93.83%, latency=263.44 ms)
Scores    : fear=93.83%, surprise=2.70%, anger=1.92%, sadness=0.66%, joy=0.58%, love=0.31%

# --model transformer
Model     : transformer (models\transformer)
Input     : I am terrified of losing everything I worked for.
Prediction: fear (confidence=99.84%, latency=252.07 ms)
Scores    : fear=99.84%, surprise=0.05%, anger=0.04%, sadness=0.03%, joy=0.02%, love=0.01%
```

*(Note: CLI latency reflects a cold-start single invocation including first CUDA kernel execution; steady-state latency after warmup is reported in [`reports/metrics.json`](reports/metrics.json).)*

### 10.5. Run Linter & Unit Tests

```bash
ruff check src tests
pytest -v
```
