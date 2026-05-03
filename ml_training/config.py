"""
Centralised, type-checked configuration for the ML training pipeline.

Override any field via CLI flags or environment variables, e.g.:
    python train_classifier.py --epochs 20 --loss asl --model roberta-base
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any

LABEL_NAMES: list[str] = [
    "Simile",
    "Metaphor",
    "Personification",
    "Alliteration",
    "Anaphora",
    "Hyperbole",
    "Oxymoron",
    "Irony",
]
NUM_LABELS = len(LABEL_NAMES)
LABEL2ID = {l: i for i, l in enumerate(LABEL_NAMES)}
ID2LABEL = {i: l for i, l in enumerate(LABEL_NAMES)}


@dataclass
class DataConfig:
    data_dir: str = "data"
    samples_per_class: int = 500
    augment_factor: int = 6
    val_ratio: float = 0.1
    test_ratio: float = 0.1
    seed: int = 42
    co_occur_prob: float = 0.12  # chance a sample gets a secondary label
    include_negatives: bool = True
    negatives_ratio: float = 0.25  # share of literal/negative samples


@dataclass
class TrainConfig:
    model_name: str = "distilbert-base-uncased"
    output_dir: str = "../backend/saved_models/classifier"
    epochs: int = 12
    batch_size: int = 16
    eval_batch_size: int = 32
    grad_accum: int = 1
    learning_rate: float = 2e-5
    head_learning_rate: float | None = None  # if set, separate LR for classifier head
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    max_length: int = 192
    label_smoothing: float = 0.0
    loss: str = "asl"  # bce | focal | asl
    focal_gamma: float = 2.0
    asl_gamma_neg: float = 4.0
    asl_gamma_pos: float = 1.0
    asl_clip: float = 0.05
    use_class_weights: bool = True
    early_stopping_patience: int = 4
    lr_scheduler: str = "cosine"  # linear | cosine | constant
    fp16: bool = True
    bf16: bool = False
    seed: int = 42
    log_steps: int = 25
    save_total_limit: int = 2
    metric_for_best: str = "f1_macro"
    threshold_search: bool = True


@dataclass
class TaggerConfig:
    model_name: str = "distilbert-base-uncased"
    output_dir: str = "../backend/saved_models/sequence_tagger"
    epochs: int = 20
    batch_size: int = 16
    learning_rate: float = 3e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    max_length: int = 128
    augment_multiplier: int = 60
    seed: int = 42


def to_dict(cfg: Any) -> dict:
    return asdict(cfg)
