"""CLI and programmatic inference for scratch BiLSTM and fine-tuned DistilBERT."""

from __future__ import annotations

import argparse
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from src.data.dataset import Vocabulary
from src.evaluation.evaluate import load_scratch_artifacts, load_transformer_artifacts
from src.models.scratch_net import EmotionBiLSTM
from src.utils import EMOTION_LABELS, get_device, setup_logging

logger = logging.getLogger(__name__)

DEFAULT_MODEL_DIRS: dict[str, Path] = {
    "scratch": Path("models/scratch"),
    "transformer": Path("models/transformer"),
}


@dataclass(frozen=True)
class PredictionResult:
    """Structured output returned for a single emotion classification prediction."""

    model_type: str
    text: str
    predicted_label: str
    confidence: float
    probabilities: dict[str, float]
    latency_ms: float


def _logits_to_prediction(
    logits: torch.Tensor,
    model_type: str,
    text: str,
    latency_ms: float,
) -> PredictionResult:
    """Convert 1D or (1, C) logits tensor into a PredictionResult."""
    probs_tensor = torch.softmax(logits.squeeze(0), dim=-1).detach().cpu()
    pred_idx = int(torch.argmax(probs_tensor).item())
    probabilities = {
        EMOTION_LABELS[idx]: round(float(probs_tensor[idx].item()), 4)
        for idx in range(len(EMOTION_LABELS))
    }
    return PredictionResult(
        model_type=model_type,
        text=text,
        predicted_label=EMOTION_LABELS[pred_idx],
        confidence=round(float(probs_tensor[pred_idx].item()), 4),
        probabilities=probabilities,
        latency_ms=round(latency_ms, 3),
    )


def predict_with_scratch_model(
    text: str,
    model: EmotionBiLSTM,
    vocab: Vocabulary,
    device: torch.device,
    max_len: int = 128,
) -> PredictionResult:
    """Run single-sentence inference using an in-memory EmotionBiLSTM model."""
    if not text or not text.strip():
        raise ValueError("Input text must be a non-empty string.")

    model.eval()
    start = time.perf_counter()
    token_ids = vocab.encode(text, max_len=max_len)
    input_ids = torch.tensor([token_ids], dtype=torch.long, device=device)
    lengths = torch.tensor([len(token_ids)], dtype=torch.long, device=device)
    with torch.no_grad():
        logits = model(input_ids, lengths)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return _logits_to_prediction(
        logits=logits,
        model_type="scratch",
        text=text,
        latency_ms=elapsed_ms,
    )


def predict_with_transformer_model(
    text: str,
    model: Any,
    tokenizer: Any,
    device: torch.device,
    max_length: int = 128,
) -> PredictionResult:
    """Run single-sentence inference using an in-memory Hugging Face sequence classifier."""
    if not text or not text.strip():
        raise ValueError("Input text must be a non-empty string.")

    model.eval()
    start = time.perf_counter()
    encoded = tokenizer(
        text,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    encoded = {k: v.to(device) for k, v in encoded.items()}
    with torch.no_grad():
        outputs = model(**encoded)
        logits = outputs.logits if hasattr(outputs, "logits") else outputs
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return _logits_to_prediction(
        logits=logits,
        model_type="transformer",
        text=text,
        latency_ms=elapsed_ms,
    )


class EmotionPredictor:
    """Loads a saved scratch or transformer model once and serves predictions."""

    def __init__(
        self,
        model_type: str,
        model_dir: Path | None = None,
        device: torch.device | None = None,
        max_length: int = 128,
    ) -> None:
        if model_type not in DEFAULT_MODEL_DIRS:
            raise ValueError(
                f"Unsupported model_type '{model_type}'. "
                f"Choose from {tuple(DEFAULT_MODEL_DIRS)}."
            )
        self.model_type = model_type
        self.model_dir = model_dir or DEFAULT_MODEL_DIRS[model_type]
        self.device = device or get_device()
        self.max_length = max_length

        if self.model_type == "scratch":
            self.model, self.vocab, config = load_scratch_artifacts(
                self.model_dir, self.device
            )
            self.tokenizer = None
            self.max_length = int(config.get("max_len", max_length))
        else:
            self.model, self.tokenizer = load_transformer_artifacts(
                self.model_dir, self.device
            )
            self.vocab = None

    def predict(self, text: str) -> PredictionResult:
        """Predict emotion label and class probabilities for a single input sentence."""
        if self.model_type == "scratch":
            assert self.vocab is not None
            return predict_with_scratch_model(
                text=text,
                model=self.model,
                vocab=self.vocab,
                device=self.device,
                max_len=self.max_length,
            )
        return predict_with_transformer_model(
            text=text,
            model=self.model,
            tokenizer=self.tokenizer,
            device=self.device,
            max_length=self.max_length,
        )


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for single-sentence emotion inference."""
    parser = argparse.ArgumentParser(
        description="Classify the emotion of a text sentence using scratch BiLSTM or DistilBERT."
    )
    parser.add_argument(
        "--model",
        type=str,
        choices=("scratch", "transformer"),
        required=True,
        help="Model backend to use for inference ('scratch' or 'transformer').",
    )
    parser.add_argument(
        "--text",
        type=str,
        required=True,
        help="Input sentence to classify.",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=None,
        help="Optional override path to model artifacts directory.",
    )
    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    predictor = EmotionPredictor(model_type=args.model, model_dir=args.model_dir)
    result = predictor.predict(args.text)

    sorted_probs = sorted(
        result.probabilities.items(),
        key=lambda item: item[1],
        reverse=True,
    )
    probs_str = ", ".join(f"{label}={prob:.2%}" for label, prob in sorted_probs)

    logger.info("Model     : %s (%s)", result.model_type, predictor.model_dir)
    logger.info("Input     : %s", result.text)
    logger.info(
        "Prediction: %s (confidence=%.2f%%, latency=%.2f ms)",
        result.predicted_label,
        result.confidence * 100.0,
        result.latency_ms,
    )
    logger.info("Scores    : %s", probs_str)


if __name__ == "__main__":
    main()
