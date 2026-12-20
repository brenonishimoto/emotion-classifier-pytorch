"""Shared utilities for reproducibility, device selection, and logging."""

from __future__ import annotations

import logging
import os
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn

EMOTION_LABELS: tuple[str, ...] = (
    "sadness",
    "joy",
    "love",
    "anger",
    "fear",
    "surprise",
)

LABEL2ID: dict[str, int] = {label: idx for idx, label in enumerate(EMOTION_LABELS)}
ID2LABEL: dict[int, str] = {idx: label for idx, label in enumerate(EMOTION_LABELS)}


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure root logging with a clean, consistent format."""
    root_logger = logging.getLogger()
    if not root_logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        root_logger.addHandler(handler)
    root_logger.setLevel(level)
    return logging.getLogger("emotion_classifier")


def set_seed(seed: int = 42) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """Automatically select CUDA if available, otherwise fall back to CPU."""
    logger = logging.getLogger(__name__)
    if torch.cuda.is_available():
        device = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        logger.info("Using CUDA device: %s (%.2f GB VRAM)", gpu_name, vram_gb)
    else:
        device = torch.device("cpu")
        logger.info("CUDA unavailable; using CPU device.")
    return device


def count_parameters(model: nn.Module, trainable_only: bool = False) -> int:
    """Return total (or trainable-only) parameter count for a PyTorch model."""
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


def get_path_size_mb(path: Path) -> float:
    """Return size in megabytes for a file or recursively for a directory."""
    if path.is_file():
        return path.stat().st_size / (1024**2)
    if path.is_dir():
        total_bytes = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
        return total_bytes / (1024**2)
    return 0.0
