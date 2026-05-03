"""
Shared utilities for the ML training pipeline.

Provides:
    * Deterministic seeding across python / numpy / torch / cuda
    * Device auto-detection (CUDA -> MPS -> CPU)
    * Rich-style structured logging
    * JSON/YAML I/O helpers
    * Pretty banner printing
"""

from __future__ import annotations

import json
import logging
import os
import random
import sys
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore


# ─── Seeding ──────────────────────────────────────────────

def set_seed(seed: int = 42) -> None:
    """Seed every RNG we touch for full reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        # Reproducible cuDNN (slight perf cost; worth it for training).
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# ─── Device ───────────────────────────────────────────────

def get_device(prefer: str | None = None) -> str:
    """
    Return the best available torch device.

    Priority: explicit `prefer` -> CUDA -> Apple MPS -> CPU.
    """
    if prefer:
        return prefer
    if torch is None:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def device_info() -> str:
    if torch is None:
        return "torch-not-installed"
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        mem = torch.cuda.get_device_properties(0).total_memory / 1e9
        return f"CUDA: {name} ({mem:.1f} GB)"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "Apple MPS"
    return "CPU"


# ─── Logging ──────────────────────────────────────────────

_LOGGERS: dict[str, logging.Logger] = {}


def get_logger(name: str = "ml_training", level: int = logging.INFO) -> logging.Logger:
    if name in _LOGGERS:
        return _LOGGERS[name]
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(
            logging.Formatter(
                "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
                datefmt="%H:%M:%S",
            )
        )
        logger.addHandler(handler)
    _LOGGERS[name] = logger
    return logger


def banner(title: str, char: str = "=", width: int = 72) -> str:
    return f"\n{char * width}\n {title}\n{char * width}"


# ─── I/O ──────────────────────────────────────────────────

def save_json(obj: Any, path: str | os.PathLike, indent: int = 2) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if is_dataclass(obj):
        obj = asdict(obj)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=indent, default=str, ensure_ascii=False)


def load_json(path: str | os.PathLike) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def ensure_dir(path: str | os.PathLike) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p
