"""Unit tests validating EmotionBiLSTM tensor shapes, masking, and gradients."""

from __future__ import annotations

import torch
from torch import nn

from src.models.scratch_net import EmotionBiLSTM


def test_bilstm_forward_output_shape_with_explicit_lengths() -> None:
    model = EmotionBiLSTM(
        vocab_size=100,
        embed_dim=32,
        hidden_dim=16,
        num_layers=2,
        num_classes=6,
        dropout=0.2,
        pad_idx=0,
    )
    input_ids = torch.tensor(
        [
            [4, 7, 2, 0, 0],
            [9, 3, 8, 5, 6],
            [2, 0, 0, 0, 0],
        ],
        dtype=torch.long,
    )
    lengths = torch.tensor([3, 5, 1], dtype=torch.long)

    logits = model(input_ids, lengths)
    assert logits.shape == (3, 6)
    assert torch.isfinite(logits).all()


def test_bilstm_forward_infers_lengths_when_omitted() -> None:
    model = EmotionBiLSTM(vocab_size=50, embed_dim=16, hidden_dim=12, num_classes=6)
    input_ids = torch.tensor([[3, 4, 0, 0], [5, 6, 7, 8]], dtype=torch.long)

    logits = model(input_ids)
    assert logits.shape == (2, 6)
    assert torch.isfinite(logits).all()


def test_bilstm_ignores_trailing_padding_tokens() -> None:
    torch.manual_seed(0)
    model = EmotionBiLSTM(
        vocab_size=50,
        embed_dim=16,
        hidden_dim=12,
        num_layers=2,
        num_classes=6,
        dropout=0.0,
        pad_idx=0,
    )
    model.eval()

    short_input = torch.tensor([[5, 9, 12]], dtype=torch.long)
    padded_input = torch.tensor([[5, 9, 12, 0, 0, 0, 0]], dtype=torch.long)

    with torch.no_grad():
        logits_short = model(short_input, torch.tensor([3]))
        logits_padded = model(padded_input, torch.tensor([3]))

    assert torch.allclose(logits_short, logits_padded, atol=1e-5)


def test_bilstm_handles_all_pad_row_without_nans() -> None:
    model = EmotionBiLSTM(vocab_size=30, embed_dim=16, hidden_dim=8, num_classes=6)
    model.eval()
    all_pad = torch.zeros((2, 4), dtype=torch.long)

    with torch.no_grad():
        logits = model(all_pad)

    assert logits.shape == (2, 6)
    assert torch.isfinite(logits).all()


def test_bilstm_backward_pass_populates_gradients() -> None:
    model = EmotionBiLSTM(vocab_size=40, embed_dim=16, hidden_dim=8, num_classes=6)
    criterion = nn.CrossEntropyLoss()

    input_ids = torch.tensor([[2, 3, 4, 0], [5, 6, 7, 8]], dtype=torch.long)
    lengths = torch.tensor([3, 4], dtype=torch.long)
    labels = torch.tensor([1, 4], dtype=torch.long)

    logits = model(input_ids, lengths)
    loss = criterion(logits, labels)
    loss.backward()

    assert model.classifier.weight.grad is not None
    assert torch.isfinite(model.classifier.weight.grad).all()
