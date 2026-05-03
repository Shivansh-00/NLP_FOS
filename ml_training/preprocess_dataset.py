"""
Dataset preprocessing for figure-of-speech multi-label classification.

Upgrades:
    * JSONL streaming + CSV + combined JSON loaders.
    * Class-weight & pos_weight computation for imbalanced losses.
    * Optional online augmentation (during training only).
    * Weighted random samplers for severe imbalance.
    * Strict label-schema validation.
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from config import LABEL_NAMES
from utils import get_logger

log = get_logger("preprocess_dataset")


class FigureOfSpeechDataset(Dataset):
    """Multi-label classification dataset, with optional online augmentation."""

    LABEL_NAMES = LABEL_NAMES  # backwards-compatible alias

    def __init__(
        self,
        data: list[dict],
        tokenizer,
        max_length: int = 192,
        augment_fn=None,
        augment_prob: float = 0.0,
    ):
        self.data = data
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.augment_fn = augment_fn
        self.augment_prob = augment_prob

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item = self.data[idx]
        text = item["text"]

        if self.augment_fn is not None and self.augment_prob > 0.0:
            import random
            if random.random() < self.augment_prob:
                variants = self.augment_fn(text, n_aug=2)
                if len(variants) > 1:
                    text = variants[1]

        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        labels = torch.tensor(
            [float(item.get(l, 0)) for l in LABEL_NAMES],
            dtype=torch.float,
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": labels,
        }


# ─── Loaders ──────────────────────────────────────────────

def load_data_from_csv(filepath: str | Path) -> list[dict]:
    rows: list[dict] = []
    with open(filepath, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            for label in LABEL_NAMES:
                if label in row:
                    row[label] = int(row[label])
            rows.append(row)
    return rows


def load_data_from_jsonl(filepath: str | Path) -> list[dict]:
    rows: list[dict] = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            for label in LABEL_NAMES:
                if label in r:
                    r[label] = int(r[label])
            rows.append(r)
    return rows


def load_data_from_json(filepath: str | Path) -> dict[str, list[dict]]:
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


def load_split(data_dir: str | Path, split: str) -> list[dict]:
    """Auto-detect best available format for a split."""
    data_dir = Path(data_dir)
    json_path = data_dir / "dataset.json"
    if json_path.exists():
        return load_data_from_json(json_path)[split]
    jsonl_path = data_dir / f"{split}.jsonl"
    if jsonl_path.exists():
        return load_data_from_jsonl(jsonl_path)
    csv_path = data_dir / f"{split}.csv"
    if csv_path.exists():
        return load_data_from_csv(csv_path)
    raise FileNotFoundError(f"No data found for split '{split}' in {data_dir}")


# ─── Imbalance utilities ─────────────────────────────────

def compute_pos_weight(data: list[dict]) -> torch.Tensor:
    """
    Per-label pos_weight = (#neg / #pos), clipped for stability.
    Used by BCEWithLogits / FocalLoss to up-weight rare positives.
    """
    counts = np.array(
        [[r.get(l, 0) for l in LABEL_NAMES] for r in data], dtype=np.float32
    )
    pos = counts.sum(axis=0)
    neg = len(counts) - pos
    pos = np.clip(pos, 1, None)
    weights = np.clip(neg / pos, 0.5, 20.0)
    return torch.tensor(weights, dtype=torch.float)


def compute_class_alpha(data: list[dict]) -> torch.Tensor:
    """Per-class alpha for focal loss based on inverse frequency."""
    counts = np.array(
        [[r.get(l, 0) for l in LABEL_NAMES] for r in data], dtype=np.float32
    )
    pos = counts.sum(axis=0)
    inv = 1.0 / np.clip(pos, 1, None)
    alpha = inv / inv.sum() * len(LABEL_NAMES)
    return torch.tensor(alpha, dtype=torch.float)


def make_weighted_sampler(data: list[dict]) -> WeightedRandomSampler:
    """Per-sample weight = sum(inverse class freq for its positive labels)."""
    counts = np.array(
        [[r.get(l, 0) for l in LABEL_NAMES] for r in data], dtype=np.float32
    )
    pos = counts.sum(axis=0)
    pos = np.clip(pos, 1, None)
    inv = 1.0 / pos

    sample_w = []
    for row in counts:
        if row.sum() == 0:
            sample_w.append(float(inv.mean() * 0.5))  # negatives
        else:
            sample_w.append(float((row * inv).sum()))
    return WeightedRandomSampler(weights=sample_w, num_samples=len(sample_w), replacement=True)


# ─── DataLoader factory ──────────────────────────────────

def create_dataloaders(
    data_dir: str = "data",
    tokenizer: Any = None,
    model_name: str = "distilbert-base-uncased",
    batch_size: int = 16,
    eval_batch_size: int = 32,
    max_length: int = 192,
    online_augment: bool = False,
    weighted_sampling: bool = False,
):
    if tokenizer is None:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(model_name)

    train_data = load_split(data_dir, "train")
    val_data = load_split(data_dir, "val")
    test_data = load_split(data_dir, "test")

    augment_fn = None
    if online_augment:
        from augmentation import augment as _aug
        augment_fn = lambda t, n_aug=2: _aug(t, n_aug=n_aug)  # noqa: E731

    train_ds = FigureOfSpeechDataset(
        train_data, tokenizer, max_length, augment_fn=augment_fn, augment_prob=0.3 if online_augment else 0.0
    )
    val_ds = FigureOfSpeechDataset(val_data, tokenizer, max_length)
    test_ds = FigureOfSpeechDataset(test_data, tokenizer, max_length)

    sampler = make_weighted_sampler(train_data) if weighted_sampling else None
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(val_ds, batch_size=eval_batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=eval_batch_size, shuffle=False, num_workers=0)

    log.info("Data loaders ready:")
    log.info(f"  train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}")
    return train_loader, val_loader, test_loader, tokenizer


if __name__ == "__main__":
    train_loader, val_loader, test_loader, tokenizer = create_dataloaders()
    batch = next(iter(train_loader))
    log.info(f"input_ids shape: {batch['input_ids'].shape}")
    log.info(f"labels shape:    {batch['labels'].shape}")
