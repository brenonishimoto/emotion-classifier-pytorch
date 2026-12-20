"""Dataset loading, custom vocabulary, and PyTorch DataLoaders for dair-ai/emotion."""

from __future__ import annotations

import json
import logging
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from functools import partial
from pathlib import Path

import torch
from datasets import DatasetDict, load_dataset
from torch.utils.data import DataLoader, Dataset

from src.utils import EMOTION_LABELS

logger = logging.getLogger(__name__)

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
_TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase text, normalize contractions, and split into alphanumeric tokens.

    The `dair-ai/emotion` corpus strips apostrophes from contractions (e.g., `didnt`,
    `im`). Removing apostrophes before regex extraction aligns raw inference text
    with the training vocabulary.
    """
    if not isinstance(text, str):
        return []
    normalized = text.lower().replace("'", "").replace("’", "")
    return _TOKEN_PATTERN.findall(normalized)


class Vocabulary:
    """Word-level vocabulary built exclusively on training data to prevent leakage."""

    def __init__(self, token_to_idx: dict[str, int] | None = None) -> None:
        if token_to_idx is None:
            self.token_to_idx: dict[str, int] = {PAD_TOKEN: 0, UNK_TOKEN: 1}
        else:
            self.token_to_idx = dict(token_to_idx)
        self.idx_to_token: dict[int, str] = {
            idx: tok for tok, idx in self.token_to_idx.items()
        }
        self.pad_idx: int = self.token_to_idx[PAD_TOKEN]
        self.unk_idx: int = self.token_to_idx[UNK_TOKEN]

    def __len__(self) -> int:
        return len(self.token_to_idx)

    @classmethod
    def build_from_texts(
        cls,
        texts: Iterable[str],
        min_freq: int = 2,
        max_size: int = 20_000,
    ) -> Vocabulary:
        """Fit vocabulary strictly on training texts with frequency and size caps."""
        counter: Counter[str] = Counter()
        for text in texts:
            counter.update(tokenize(text))

        token_to_idx: dict[str, int] = {PAD_TOKEN: 0, UNK_TOKEN: 1}
        # Sort by descending frequency, then alphabetically for full determinism.
        sorted_tokens = sorted(counter.items(), key=lambda item: (-item[1], item[0]))
        for token, freq in sorted_tokens:
            if freq < min_freq:
                continue
            if len(token_to_idx) >= max_size:
                break
            token_to_idx[token] = len(token_to_idx)

        logger.info(
            "Built vocabulary: %d tokens (unique raw=%d, min_freq=%d, max_size=%d).",
            len(token_to_idx),
            len(counter),
            min_freq,
            max_size,
        )
        return cls(token_to_idx)

    def encode(self, text: str, max_len: int | None = None) -> list[int]:
        """Convert a text string into a non-empty list of token IDs."""
        tokens = tokenize(text)
        if max_len is not None:
            tokens = tokens[:max_len]
        if not tokens:
            return [self.unk_idx]
        return [self.token_to_idx.get(tok, self.unk_idx) for tok in tokens]

    def save(self, path: Path) -> None:
        """Persist vocabulary mapping to JSON."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as fp:
            json.dump(self.token_to_idx, fp, ensure_ascii=False, indent=2)
        logger.info("Saved vocabulary (%d tokens) to %s", len(self), path)

    @classmethod
    def load(cls, path: Path) -> Vocabulary:
        """Load vocabulary mapping from JSON."""
        with path.open("r", encoding="utf-8") as fp:
            token_to_idx = json.load(fp)
        return cls(token_to_idx)


def _clean_split(
    texts: Sequence[object],
    labels: Sequence[object],
    split_name: str,
) -> tuple[list[str], list[int]]:
    """Validate rows for null/empty texts or invalid labels and log summary stats."""
    valid_texts: list[str] = []
    valid_labels: list[int] = []
    dropped = 0
    num_classes = len(EMOTION_LABELS)

    for text, label in zip(texts, labels, strict=True):
        if (
            not isinstance(text, str)
            or not text.strip()
            or label is None
            or not isinstance(label, int)
            or not (0 <= label < num_classes)
        ):
            dropped += 1
            continue
        valid_texts.append(text)
        valid_labels.append(label)

    if dropped > 0:
        logger.warning(
            "Split '%s': dropped %d invalid/empty rows out of %d.",
            split_name,
            dropped,
            len(texts),
        )
    else:
        logger.info(
            "Split '%s': %d valid samples (0 missing/empty rows).",
            split_name,
            len(valid_texts),
        )

    counts = Counter(valid_labels)
    dist_str = ", ".join(
        f"{EMOTION_LABELS[idx]}={counts.get(idx, 0)}" for idx in range(num_classes)
    )
    logger.info("Split '%s' class distribution: %s", split_name, dist_str)
    return valid_texts, valid_labels


def load_emotion_splits(
    dataset_name: str = "dair-ai/emotion",
) -> dict[str, tuple[list[str], list[int]]]:
    """Download and validate train, validation, and test splits of dair-ai/emotion."""
    logger.info("Loading dataset '%s' from Hugging Face Hub...", dataset_name)
    raw_dataset: DatasetDict = load_dataset(dataset_name)

    splits: dict[str, tuple[list[str], list[int]]] = {}
    for split_name in ("train", "validation", "test"):
        split = raw_dataset[split_name]
        splits[split_name] = _clean_split(
            split["text"],
            split["label"],
            split_name=split_name,
        )
    return splits


class EmotionScratchDataset(Dataset[tuple[torch.Tensor, int]]):
    """PyTorch Dataset encoding raw texts with a custom Vocabulary."""

    def __init__(
        self,
        texts: Sequence[str],
        labels: Sequence[int],
        vocab: Vocabulary,
        max_len: int = 128,
    ) -> None:
        if len(texts) != len(labels):
            raise ValueError("texts and labels must have the same length.")
        self.texts = list(texts)
        self.labels = list(labels)
        self.vocab = vocab
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        token_ids = self.vocab.encode(self.texts[idx], max_len=self.max_len)
        return torch.tensor(token_ids, dtype=torch.long), int(self.labels[idx])


def collate_scratch_batch(
    batch: Sequence[tuple[torch.Tensor, int]],
    pad_idx: int = 0,
) -> dict[str, torch.Tensor]:
    """Pad variable-length sequences dynamically to the longest sequence in batch."""
    sequences, labels = zip(*batch, strict=True)
    lengths = torch.tensor([len(seq) for seq in sequences], dtype=torch.long)
    max_seq_len = int(lengths.max().item())

    padded = torch.full(
        (len(sequences), max_seq_len),
        fill_value=pad_idx,
        dtype=torch.long,
    )
    for row_idx, seq in enumerate(sequences):
        padded[row_idx, : len(seq)] = seq

    return {
        "input_ids": padded,
        "lengths": lengths,
        "labels": torch.tensor(labels, dtype=torch.long),
    }


def create_scratch_dataloaders(
    splits: dict[str, tuple[list[str], list[int]]],
    batch_size: int = 64,
    max_len: int = 128,
    min_freq: int = 2,
    max_vocab_size: int = 20_000,
    seed: int = 42,
    num_workers: int = 0,
) -> tuple[dict[str, DataLoader[dict[str, torch.Tensor]]], Vocabulary]:
    """Fit Vocabulary on train split only and build PyTorch DataLoaders for all splits."""
    train_texts, _ = splits["train"]
    vocab = Vocabulary.build_from_texts(
        train_texts,
        min_freq=min_freq,
        max_size=max_vocab_size,
    )

    collate_fn = partial(collate_scratch_batch, pad_idx=vocab.pad_idx)
    generator = torch.Generator()
    generator.manual_seed(seed)

    dataloaders: dict[str, DataLoader[dict[str, torch.Tensor]]] = {}
    for split_name in ("train", "validation", "test"):
        texts, labels = splits[split_name]
        dataset = EmotionScratchDataset(
            texts=texts,
            labels=labels,
            vocab=vocab,
            max_len=max_len,
        )
        is_train = split_name == "train"
        dataloaders[split_name] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=is_train,
            collate_fn=collate_fn,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            generator=generator if is_train else None,
        )

    return dataloaders, vocab
