"""Unit tests for tokenization, custom Vocabulary, Dataset, and DataLoaders."""

from __future__ import annotations

from pathlib import Path

import torch

from src.data.dataset import (
    PAD_TOKEN,
    UNK_TOKEN,
    EmotionScratchDataset,
    Vocabulary,
    collate_scratch_batch,
    create_scratch_dataloaders,
    tokenize,
)


def test_tokenize_normalizes_case_and_contractions() -> None:
    assert tokenize("I'm SO happy, didn't expect this!") == [
        "im",
        "so",
        "happy",
        "didnt",
        "expect",
        "this",
    ]
    assert tokenize("   ") == []


def test_vocabulary_build_respects_min_freq_max_size_and_special_tokens() -> None:
    texts = [
        "happy joy happy",
        "happy sad",
        "sad anger",
        "rareword",
    ]
    vocab = Vocabulary.build_from_texts(texts, min_freq=2, max_size=5)

    assert vocab.token_to_idx[PAD_TOKEN] == 0
    assert vocab.token_to_idx[UNK_TOKEN] == 1
    assert "happy" in vocab.token_to_idx
    assert "sad" in vocab.token_to_idx
    assert "rareword" not in vocab.token_to_idx
    assert len(vocab) <= 5


def test_vocabulary_encode_handles_unknown_truncation_and_empty_text() -> None:
    vocab = Vocabulary.build_from_texts(["i feel great", "i feel great"], min_freq=2)

    encoded = vocab.encode("i feel unseen_token extra", max_len=3)
    assert len(encoded) == 3
    assert encoded[2] == vocab.unk_idx

    # Empty or punctuation-only text falls back to a single <UNK> token (len >= 1).
    assert vocab.encode("!!!") == [vocab.unk_idx]


def test_vocabulary_save_and_load_roundtrip(tmp_path: Path) -> None:
    vocab = Vocabulary.build_from_texts(["love joy", "love sadness"], min_freq=1)
    vocab_path = tmp_path / "vocab.json"
    vocab.save(vocab_path)

    loaded = Vocabulary.load(vocab_path)
    assert loaded.token_to_idx == vocab.token_to_idx
    assert loaded.pad_idx == 0
    assert loaded.unk_idx == 1


def test_dataset_and_dynamic_padding_collate() -> None:
    vocab = Vocabulary.build_from_texts(
        ["happy day", "happy very long day today"], min_freq=1
    )
    dataset = EmotionScratchDataset(
        texts=["happy", "happy very long day today"],
        labels=[1, 0],
        vocab=vocab,
        max_len=16,
    )
    batch = collate_scratch_batch([dataset[0], dataset[1]], pad_idx=vocab.pad_idx)

    assert batch["input_ids"].shape == (2, 5)
    assert batch["lengths"].tolist() == [1, 5]
    assert batch["labels"].tolist() == [1, 0]
    assert torch.all(batch["input_ids"][0, 1:] == vocab.pad_idx)


def test_create_scratch_dataloaders_fits_vocab_only_on_train() -> None:
    splits = {
        "train": (["happy joy", "happy sadness"], [1, 0]),
        "validation": (["leakageword happy"], [1]),
        "test": (["testonlyword joy"], [1]),
    }
    loaders, vocab = create_scratch_dataloaders(
        splits=splits,
        batch_size=2,
        max_len=16,
        min_freq=1,
        seed=42,
    )

    assert "happy" in vocab.token_to_idx
    assert "leakageword" not in vocab.token_to_idx
    assert "testonlyword" not in vocab.token_to_idx

    train_batch = next(iter(loaders["train"]))
    assert train_batch["input_ids"].ndim == 2
    assert train_batch["lengths"].shape == (2,)
    assert train_batch["labels"].shape == (2,)
