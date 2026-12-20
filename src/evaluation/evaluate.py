"""Comparative test-set evaluation for scratch BiLSTM vs. fine-tuned DistilBERT."""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.data.dataset import (
    EmotionScratchDataset,
    Vocabulary,
    collate_scratch_batch,
    load_emotion_splits,
)
from src.models.scratch_net import EmotionBiLSTM
from src.utils import (
    EMOTION_LABELS,
    count_parameters,
    get_device,
    get_path_size_mb,
    set_seed,
    setup_logging,
)

logger = logging.getLogger(__name__)


def _sync_device(device: torch.device) -> None:
    """Synchronize CUDA stream for accurate GPU latency measurements."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def compute_classification_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
) -> dict[str, Any]:
    """Compute Macro F1, Weighted F1, Accuracy, per-class F1, and confusion matrix."""
    num_classes = len(EMOTION_LABELS)
    label_ids = list(range(num_classes))

    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    accuracy = float(accuracy_score(y_true, y_pred))
    per_class_scores = f1_score(
        y_true,
        y_pred,
        labels=label_ids,
        average=None,
        zero_division=0,
    )
    per_class_f1 = {
        EMOTION_LABELS[idx]: round(float(score), 4)
        for idx, score in enumerate(per_class_scores)
    }
    cm = confusion_matrix(y_true, y_pred, labels=label_ids).tolist()

    return {
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "accuracy": round(accuracy, 4),
        "per_class_f1": per_class_f1,
        "confusion_matrix": cm,
    }


def measure_inference_latency(
    predict_single_fn: Callable[[str], int],
    texts: Sequence[str],
    device: torch.device,
    warmup_runs: int = 20,
    num_samples: int = 200,
) -> dict[str, float]:
    """Measure single-sample end-to-end inference latency (ms/sample) after warmup."""
    if not texts:
        return {
            "avg_inference_ms_per_sample": 0.0,
            "p50_inference_ms": 0.0,
            "p95_inference_ms": 0.0,
        }

    warmup_texts = [texts[i % len(texts)] for i in range(warmup_runs)]
    for text in warmup_texts:
        predict_single_fn(text)
    _sync_device(device)

    eval_texts = texts[: min(num_samples, len(texts))]
    latencies_ms: list[float] = []
    for text in eval_texts:
        _sync_device(device)
        start = time.perf_counter()
        predict_single_fn(text)
        _sync_device(device)
        latencies_ms.append((time.perf_counter() - start) * 1000.0)

    arr = np.array(latencies_ms, dtype=np.float64)
    return {
        "avg_inference_ms_per_sample": round(float(arr.mean()), 4),
        "p50_inference_ms": round(float(np.percentile(arr, 50)), 4),
        "p95_inference_ms": round(float(np.percentile(arr, 95)), 4),
    }


def load_scratch_artifacts(
    model_dir: Path,
    device: torch.device,
) -> tuple[EmotionBiLSTM, Vocabulary, dict[str, Any]]:
    """Load trained EmotionBiLSTM weights, vocabulary, and config from disk."""
    checkpoint_path = model_dir / "best_model.pt"
    vocab_path = model_dir / "vocab.json"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Scratch checkpoint not found: {checkpoint_path}")
    if not vocab_path.exists():
        raise FileNotFoundError(f"Vocabulary file not found: {vocab_path}")

    vocab = Vocabulary.load(vocab_path)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    config: dict[str, Any] = checkpoint["config"]

    model = EmotionBiLSTM(
        vocab_size=int(config["vocab_size"]),
        embed_dim=int(config["embed_dim"]),
        hidden_dim=int(config["hidden_dim"]),
        num_layers=int(config["num_layers"]),
        num_classes=int(config["num_classes"]),
        dropout=float(config["dropout"]),
        pad_idx=int(config["pad_idx"]),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, vocab, config


def load_transformer_artifacts(
    model_dir: Path,
    device: torch.device,
) -> tuple[Any, Any]:
    """Load fine-tuned Hugging Face sequence classifier and tokenizer from disk."""
    if not model_dir.exists() or not (model_dir / "config.json").exists():
        raise FileNotFoundError(f"Transformer model directory not found: {model_dir}")

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    model = AutoModelForSequenceClassification.from_pretrained(str(model_dir)).to(
        device
    )
    if hasattr(model, "use_kernels"):
        model.use_kernels = False
    model.eval()
    return model, tokenizer


def evaluate_scratch(
    model_dir: Path,
    test_texts: Sequence[str],
    test_labels: Sequence[int],
    device: torch.device,
    batch_size: int = 64,
    latency_samples: int = 200,
) -> dict[str, Any]:
    """Evaluate from-scratch BiLSTM on the test split and measure inference latency."""
    logger.info("Evaluating from-scratch BiLSTM from %s...", model_dir)
    model, vocab, config = load_scratch_artifacts(model_dir, device)
    max_len = int(config.get("max_len", 128))

    test_ds = EmotionScratchDataset(
        texts=test_texts,
        labels=test_labels,
        vocab=vocab,
        max_len=max_len,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=partial(collate_scratch_batch, pad_idx=vocab.pad_idx),
    )

    preds: list[int] = []
    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch["input_ids"].to(device)
            lengths = batch["lengths"].to(device)
            logits = model(input_ids, lengths)
            preds.extend(logits.argmax(dim=1).cpu().tolist())

    def predict_single(text: str) -> int:
        token_ids = vocab.encode(text, max_len=max_len)
        input_ids = torch.tensor([token_ids], dtype=torch.long, device=device)
        lengths = torch.tensor([len(token_ids)], dtype=torch.long, device=device)
        with torch.no_grad():
            logits = model(input_ids, lengths)
            return int(logits.argmax(dim=1).item())

    metrics = compute_classification_metrics(test_labels, preds)
    latency = measure_inference_latency(
        predict_single_fn=predict_single,
        texts=test_texts,
        device=device,
        num_samples=latency_samples,
    )

    result = {
        "architecture": "EmotionBiLSTM (PyTorch from scratch)",
        **metrics,
        **latency,
        "num_parameters": count_parameters(model),
        "model_size_mb": round(get_path_size_mb(model_dir), 2),
    }
    logger.info(
        "Scratch BiLSTM | macro_f1=%.4f | accuracy=%.4f | latency=%.3f ms/sample | "
        "params=%s | size=%.2f MB",
        result["macro_f1"],
        result["accuracy"],
        result["avg_inference_ms_per_sample"],
        f"{result['num_parameters']:,}",
        result["model_size_mb"],
    )
    return result


def evaluate_transformer(
    model_dir: Path,
    test_texts: Sequence[str],
    test_labels: Sequence[int],
    device: torch.device,
    batch_size: int = 32,
    max_length: int = 128,
    latency_samples: int = 200,
) -> dict[str, Any]:
    """Evaluate fine-tuned DistilBERT on the test split and measure inference latency."""
    logger.info("Evaluating fine-tuned DistilBERT from %s...", model_dir)
    model, tokenizer = load_transformer_artifacts(model_dir, device)

    preds: list[int] = []
    with torch.no_grad():
        for start_idx in range(0, len(test_texts), batch_size):
            batch_texts = list(test_texts[start_idx : start_idx + batch_size])
            encoded = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            encoded = {k: v.to(device) for k, v in encoded.items()}
            logits = model(**encoded).logits
            preds.extend(logits.argmax(dim=-1).cpu().tolist())

    def predict_single(text: str) -> int:
        encoded = tokenizer(
            text,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        encoded = {k: v.to(device) for k, v in encoded.items()}
        with torch.no_grad():
            logits = model(**encoded).logits
            return int(logits.argmax(dim=-1).item())

    metrics = compute_classification_metrics(test_labels, preds)
    latency = measure_inference_latency(
        predict_single_fn=predict_single,
        texts=test_texts,
        device=device,
        num_samples=latency_samples,
    )

    result = {
        "architecture": "distilbert-base-uncased (Transfer Learning)",
        **metrics,
        **latency,
        "num_parameters": count_parameters(model),
        "model_size_mb": round(get_path_size_mb(model_dir), 2),
    }
    logger.info(
        "DistilBERT     | macro_f1=%.4f | accuracy=%.4f | latency=%.3f ms/sample | "
        "params=%s | size=%.2f MB",
        result["macro_f1"],
        result["accuracy"],
        result["avg_inference_ms_per_sample"],
        f"{result['num_parameters']:,}",
        result["model_size_mb"],
    )
    return result


def build_comparison_summary(
    scratch_metrics: dict[str, Any],
    transformer_metrics: dict[str, Any],
) -> dict[str, float]:
    """Summarize relative performance and efficiency trade-offs between models."""
    scratch_latency = max(scratch_metrics["avg_inference_ms_per_sample"], 1e-9)
    scratch_size = max(scratch_metrics["model_size_mb"], 1e-9)
    scratch_params = max(scratch_metrics["num_parameters"], 1)

    return {
        "macro_f1_gain_transformer_vs_scratch": round(
            transformer_metrics["macro_f1"] - scratch_metrics["macro_f1"], 4
        ),
        "accuracy_gain_transformer_vs_scratch": round(
            transformer_metrics["accuracy"] - scratch_metrics["accuracy"], 4
        ),
        "latency_ratio_transformer_vs_scratch": round(
            transformer_metrics["avg_inference_ms_per_sample"] / scratch_latency, 2
        ),
        "size_ratio_transformer_vs_scratch": round(
            transformer_metrics["model_size_mb"] / scratch_size, 2
        ),
        "param_ratio_transformer_vs_scratch": round(
            transformer_metrics["num_parameters"] / scratch_params, 2
        ),
    }


def run_evaluation(
    scratch_dir: Path = Path("models/scratch"),
    transformer_dir: Path = Path("models/transformer"),
    output_path: Path = Path("reports/metrics.json"),
    models_to_eval: Sequence[str] = ("scratch", "transformer"),
    batch_size: int = 32,
    max_length: int = 128,
    latency_samples: int = 200,
    seed: int = 42,
) -> dict[str, Any]:
    """Run unified test-set evaluation and persist comparative report to JSON."""
    set_seed(seed)
    device = get_device()
    splits = load_emotion_splits()
    test_texts, test_labels = splits["test"]

    report: dict[str, Any] = {
        "metadata": {
            "dataset": "dair-ai/emotion",
            "split": "test",
            "num_test_samples": len(test_texts),
            "labels": list(EMOTION_LABELS),
            "device": str(device),
            "latency_samples": min(latency_samples, len(test_texts)),
            "seed": seed,
        },
        "models": {},
    }

    if "scratch" in models_to_eval:
        report["models"]["scratch"] = evaluate_scratch(
            model_dir=scratch_dir,
            test_texts=test_texts,
            test_labels=test_labels,
            device=device,
            batch_size=max(batch_size, 64),
            latency_samples=latency_samples,
        )

    if "transformer" in models_to_eval:
        report["models"]["transformer"] = evaluate_transformer(
            model_dir=transformer_dir,
            test_texts=test_texts,
            test_labels=test_labels,
            device=device,
            batch_size=batch_size,
            max_length=max_length,
            latency_samples=latency_samples,
        )

    if "scratch" in report["models"] and "transformer" in report["models"]:
        report["comparison"] = build_comparison_summary(
            report["models"]["scratch"],
            report["models"]["transformer"],
        )
        comp = report["comparison"]
        logger.info(
            "Comparison (DistilBERT vs Scratch) | Macro F1 delta=%+.4f | "
            "Acc delta=%+.4f | Latency=%.2fx | Size=%.2fx | Params=%.2fx",
            comp["macro_f1_gain_transformer_vs_scratch"],
            comp["accuracy_gain_transformer_vs_scratch"],
            comp["latency_ratio_transformer_vs_scratch"],
            comp["size_ratio_transformer_vs_scratch"],
            comp["param_ratio_transformer_vs_scratch"],
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fp:
        json.dump(report, fp, indent=2, ensure_ascii=False)
    logger.info("Saved comparative evaluation report to %s", output_path)
    return report


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for comparative model evaluation."""
    parser = argparse.ArgumentParser(
        description="Evaluate scratch BiLSTM and DistilBERT on dair-ai/emotion test set."
    )
    parser.add_argument("--scratch-dir", type=Path, default=Path("models/scratch"))
    parser.add_argument(
        "--transformer-dir", type=Path, default=Path("models/transformer")
    )
    parser.add_argument(
        "--output-path", type=Path, default=Path("reports/metrics.json")
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=("scratch", "transformer"),
        default=["scratch", "transformer"],
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--latency-samples", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    run_evaluation(
        scratch_dir=args.scratch_dir,
        transformer_dir=args.transformer_dir,
        output_path=args.output_path,
        models_to_eval=args.models,
        batch_size=args.batch_size,
        max_length=args.max_length,
        latency_samples=args.latency_samples,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
