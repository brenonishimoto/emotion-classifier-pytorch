"""Unit tests for inference and evaluation helpers using dummy models (offline)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from src.data.dataset import Vocabulary
from src.evaluation.evaluate import (
    build_comparison_summary,
    compute_classification_metrics,
)
from src.inference import (
    EmotionPredictor,
    predict_with_transformer_model,
)
from src.models.scratch_net import EmotionBiLSTM
from src.utils import EMOTION_LABELS


class _DummyTransformer(nn.Module):
    """Minimal offline transformer stub returning deterministic logits."""

    def __init__(self, num_classes: int = 6) -> None:
        super().__init__()
        self.proj = nn.Linear(4, num_classes)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> SimpleNamespace:
        batch_size = input_ids.size(0)
        dummy_features = torch.ones((batch_size, 4), device=input_ids.device)
        return SimpleNamespace(logits=self.proj(dummy_features))


class _DummyTokenizer:
    """Minimal offline tokenizer stub mimicking Hugging Face return_tensors='pt'."""

    def __call__(
        self,
        text: str,
        truncation: bool = True,
        max_length: int = 128,
        return_tensors: str = "pt",
    ) -> dict[str, torch.Tensor]:
        token_count = min(max(len(text.split()), 1), max_length)
        return {
            "input_ids": torch.ones((1, token_count), dtype=torch.long),
            "attention_mask": torch.ones((1, token_count), dtype=torch.long),
        }


def _create_dummy_scratch_artifacts(model_dir: Path) -> None:
    vocab = Vocabulary.build_from_texts(
        ["i feel really happy today", "i feel sad and tired"], min_freq=1
    )
    vocab.save(model_dir / "vocab.json")

    model = EmotionBiLSTM(
        vocab_size=len(vocab),
        embed_dim=16,
        hidden_dim=8,
        num_layers=1,
        num_classes=len(EMOTION_LABELS),
        dropout=0.0,
        pad_idx=vocab.pad_idx,
    )
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": {**model.get_config(), "max_len": 32},
            "epoch": 1,
            "val_macro_f1": 0.5,
            "val_accuracy": 0.5,
        },
        model_dir / "best_model.pt",
    )


def test_emotion_predictor_scratch_end_to_end(tmp_path: Path) -> None:
    _create_dummy_scratch_artifacts(tmp_path)
    predictor = EmotionPredictor(
        model_type="scratch",
        model_dir=tmp_path,
        device=torch.device("cpu"),
    )

    result = predictor.predict("I feel really happy today!")
    assert result.model_type == "scratch"
    assert result.predicted_label in EMOTION_LABELS
    assert 0.0 <= result.confidence <= 1.0
    assert set(result.probabilities.keys()) == set(EMOTION_LABELS)
    assert pytest.approx(sum(result.probabilities.values()), abs=1e-2) == 1.0
    assert result.latency_ms >= 0.0


def test_predict_with_dummy_transformer() -> None:
    model = _DummyTransformer(num_classes=len(EMOTION_LABELS))
    tokenizer = _DummyTokenizer()

    result = predict_with_transformer_model(
        text="What an unexpected surprise!",
        model=model,
        tokenizer=tokenizer,
        device=torch.device("cpu"),
    )
    assert result.model_type == "transformer"
    assert result.predicted_label in EMOTION_LABELS
    assert set(result.probabilities.keys()) == set(EMOTION_LABELS)
    assert pytest.approx(sum(result.probabilities.values()), abs=1e-2) == 1.0


def test_predictor_rejects_empty_text_and_invalid_model_type(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Unsupported model_type"):
        EmotionPredictor(model_type="invalid", model_dir=tmp_path)

    _create_dummy_scratch_artifacts(tmp_path)
    predictor = EmotionPredictor(
        model_type="scratch",
        model_dir=tmp_path,
        device=torch.device("cpu"),
    )
    with pytest.raises(ValueError, match="non-empty"):
        predictor.predict("   ")


def test_compute_classification_metrics_and_comparison_summary() -> None:
    y_true = [0, 1, 2, 3, 4, 5]
    y_pred = [0, 1, 2, 3, 4, 5]
    metrics = compute_classification_metrics(y_true, y_pred)

    assert metrics["macro_f1"] == 1.0
    assert metrics["accuracy"] == 1.0
    assert len(metrics["confusion_matrix"]) == 6
    assert len(metrics["confusion_matrix"][0]) == 6

    summary = build_comparison_summary(
        scratch_metrics={
            "macro_f1": 0.80,
            "accuracy": 0.85,
            "avg_inference_ms_per_sample": 1.0,
            "model_size_mb": 10.0,
            "num_parameters": 2_000_000,
        },
        transformer_metrics={
            "macro_f1": 0.90,
            "accuracy": 0.93,
            "avg_inference_ms_per_sample": 8.0,
            "model_size_mb": 250.0,
            "num_parameters": 66_000_000,
        },
    )
    assert summary["macro_f1_gain_transformer_vs_scratch"] == 0.1
    assert summary["latency_ratio_transformer_vs_scratch"] == 8.0
    assert summary["size_ratio_transformer_vs_scratch"] == 25.0
