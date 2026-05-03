"""
Production-grade fine-tuning for figure-of-speech multi-label classification.

Headline upgrades:
    * Pluggable losses: BCEWithLogits / Focal / **Asymmetric Loss** (SOTA).
    * Class weights + pos_weight auto-computed from training data.
    * Optional weighted random sampler for severe imbalance.
    * Cosine LR schedule + warmup, gradient accumulation, FP16/BF16.
    * Per-class threshold tuning on the validation set after training.
    * Saves: best model, tokenizer, config, label_map.json, thresholds.json,
      training_metrics.json, and a Markdown summary.
    * Resume from checkpoint, deterministic seeding.

Backwards-compatible: still produces the same artifacts under
`../backend/saved_models/classifier`.
"""

from __future__ import annotations

import argparse
import os
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score, precision_score, recall_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

from config import ID2LABEL, LABEL2ID, LABEL_NAMES, NUM_LABELS, TrainConfig
from losses import build_loss
from preprocess_dataset import (
    FigureOfSpeechDataset,
    compute_class_alpha,
    compute_pos_weight,
    load_split,
    make_weighted_sampler,
)
from utils import banner, device_info, ensure_dir, get_logger, save_json, set_seed

log = get_logger("train_classifier")


# ─── Metrics ─────────────────────────────────────────────

def _multi_label_metrics(probs: np.ndarray, labels: np.ndarray, threshold: float = 0.5) -> dict:
    preds = (probs > threshold).astype(int)
    metrics = {
        "f1_micro": f1_score(labels, preds, average="micro", zero_division=0),
        "f1_macro": f1_score(labels, preds, average="macro", zero_division=0),
        "f1_weighted": f1_score(labels, preds, average="weighted", zero_division=0),
        "precision": precision_score(labels, preds, average="micro", zero_division=0),
        "recall": recall_score(labels, preds, average="micro", zero_division=0),
    }
    f1_per = f1_score(labels, preds, average=None, zero_division=0)
    for i, name in enumerate(LABEL_NAMES):
        if i < len(f1_per):
            metrics[f"f1_{name.lower()}"] = float(f1_per[i])
    return metrics


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    probs = torch.sigmoid(torch.tensor(logits)).numpy()
    return _multi_label_metrics(probs, labels)


# ─── Custom trainer with pluggable loss ──────────────────

class FOSTrainer(Trainer):
    """Trainer subclass that supports BCE / Focal / Asymmetric loss."""

    def __init__(self, *args, loss_fn=None, **kwargs):
        super().__init__(*args, **kwargs)
        self._loss_fn = loss_fn

    def compute_loss(self, model, inputs, return_outputs=False, **_kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        if self._loss_fn is not None:
            loss = self._loss_fn(logits, labels.float())
        else:
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, labels.float())
        return (loss, outputs) if return_outputs else loss


# ─── Threshold tuning ────────────────────────────────────

def tune_thresholds(probs: np.ndarray, labels: np.ndarray) -> tuple[list[float], dict]:
    """
    Per-class threshold search maximising F1 on the validation set.
    """
    thresholds: list[float] = []
    grid = np.linspace(0.1, 0.9, 17)
    for i in range(labels.shape[1]):
        best_t, best_f1 = 0.5, -1.0
        for t in grid:
            preds = (probs[:, i] > t).astype(int)
            f1 = f1_score(labels[:, i], preds, zero_division=0)
            if f1 > best_f1:
                best_f1, best_t = f1, float(t)
        thresholds.append(best_t)

    preds = np.zeros_like(labels)
    for i, t in enumerate(thresholds):
        preds[:, i] = (probs[:, i] > t).astype(int)

    summary = {
        "f1_macro_tuned": f1_score(labels, preds, average="macro", zero_division=0),
        "f1_micro_tuned": f1_score(labels, preds, average="micro", zero_division=0),
        "thresholds": dict(zip(LABEL_NAMES, thresholds)),
    }
    return thresholds, summary


# ─── Main train fn ───────────────────────────────────────

def train(cfg: TrainConfig, data_dir: str = "data") -> dict:
    set_seed(cfg.seed)
    ensure_dir(cfg.output_dir)

    log.info(banner("Figure-of-Speech Classifier Training"))
    log.info(f"Model:           {cfg.model_name}")
    log.info(f"Loss:            {cfg.loss}")
    log.info(f"Output:          {cfg.output_dir}")
    log.info(f"Epochs:          {cfg.epochs}")
    log.info(f"Batch size:      {cfg.batch_size} (grad-accum {cfg.grad_accum})")
    log.info(f"Learning rate:   {cfg.learning_rate}")
    log.info(f"Scheduler:       {cfg.lr_scheduler} (warmup ratio {cfg.warmup_ratio})")
    log.info(f"Max length:      {cfg.max_length}")
    log.info(f"Device:          {device_info()}")

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)

    train_data = load_split(data_dir, "train")
    val_data = load_split(data_dir, "val")
    log.info(f"Train: {len(train_data)} | Val: {len(val_data)}")

    train_ds = FigureOfSpeechDataset(train_data, tokenizer, cfg.max_length)
    val_ds = FigureOfSpeechDataset(val_data, tokenizer, cfg.max_length)

    pos_weight = compute_pos_weight(train_data) if cfg.use_class_weights else None
    alpha = compute_class_alpha(train_data) if cfg.use_class_weights else None
    log.info(f"pos_weight: {pos_weight.tolist() if pos_weight is not None else None}")

    loss_fn = build_loss(
        cfg.loss,
        pos_weight=pos_weight,
        alpha=alpha,
        gamma=cfg.focal_gamma,
        gamma_neg=cfg.asl_gamma_neg,
        gamma_pos=cfg.asl_gamma_pos,
        clip=cfg.asl_clip,
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        cfg.model_name,
        num_labels=NUM_LABELS,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        problem_type="multi_label_classification",
    )

    fp16 = cfg.fp16 and torch.cuda.is_available() and not cfg.bf16
    bf16 = cfg.bf16 and torch.cuda.is_available()

    training_args = TrainingArguments(
        output_dir=cfg.output_dir,
        num_train_epochs=cfg.epochs,
        per_device_train_batch_size=cfg.batch_size,
        per_device_eval_batch_size=cfg.eval_batch_size,
        gradient_accumulation_steps=cfg.grad_accum,
        learning_rate=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
        warmup_ratio=cfg.warmup_ratio,
        lr_scheduler_type=cfg.lr_scheduler,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model=cfg.metric_for_best,
        greater_is_better=True,
        logging_dir=os.path.join(cfg.output_dir, "logs"),
        logging_steps=cfg.log_steps,
        save_total_limit=cfg.save_total_limit,
        report_to="none",
        fp16=fp16,
        bf16=bf16,
        dataloader_num_workers=0,
        seed=cfg.seed,
        data_seed=cfg.seed,
        remove_unused_columns=False,
        label_names=["labels"],
    )

    trainer = FOSTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
        loss_fn=loss_fn,
        processing_class=tokenizer,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=cfg.early_stopping_patience)],
    )

    log.info("Starting training...")
    train_result = trainer.train()

    # Save best model + tokenizer
    trainer.save_model(cfg.output_dir)
    tokenizer.save_pretrained(cfg.output_dir)

    # Final eval on val
    log.info(banner("Final Validation Evaluation"))
    eval_result = trainer.evaluate()
    for k, v in sorted(eval_result.items()):
        if k.startswith("eval_") and isinstance(v, (int, float)):
            log.info(f"  {k[5:]:24s}: {v:.4f}")

    # Threshold tuning
    thresholds_out: dict = {l: 0.5 for l in LABEL_NAMES}
    if cfg.threshold_search:
        log.info(banner("Per-Class Threshold Search"))
        preds = trainer.predict(val_ds)
        probs = torch.sigmoid(torch.tensor(preds.predictions)).numpy()
        labels = preds.label_ids
        thresholds, summary = tune_thresholds(probs, labels)
        thresholds_out = {l: t for l, t in zip(LABEL_NAMES, thresholds)}
        log.info(f"Tuned F1 macro: {summary['f1_macro_tuned']:.4f}")
        log.info(f"Tuned F1 micro: {summary['f1_micro_tuned']:.4f}")
        for l, t in thresholds_out.items():
            log.info(f"  threshold[{l:16s}] = {t:.2f}")
        save_json(summary, Path(cfg.output_dir) / "threshold_search.json")

    # Save artefacts
    save_json(thresholds_out, Path(cfg.output_dir) / "thresholds.json")
    save_json({"labels": LABEL_NAMES, "label2id": LABEL2ID, "id2label": ID2LABEL},
              Path(cfg.output_dir) / "label_map.json")
    save_json(asdict(cfg), Path(cfg.output_dir) / "training_config.json")
    save_json(
        {
            "train_runtime_sec": float(train_result.metrics.get("train_runtime", 0.0)),
            "train_samples_per_second": float(train_result.metrics.get("train_samples_per_second", 0.0)),
            "best_metric": float(trainer.state.best_metric or 0.0),
            "best_model_checkpoint": str(trainer.state.best_model_checkpoint or ""),
            "eval": {k: float(v) for k, v in eval_result.items() if isinstance(v, (int, float))},
        },
        Path(cfg.output_dir) / "training_metrics.json",
    )

    # Markdown summary
    md = _build_markdown_summary(cfg, eval_result, thresholds_out)
    (Path(cfg.output_dir) / "TRAINING_REPORT.md").write_text(md, encoding="utf-8")

    log.info(f"\n✓ Model + artefacts saved to: {Path(cfg.output_dir).resolve()}")
    log.info("✓ Training complete.")
    return eval_result


def _build_markdown_summary(cfg: TrainConfig, eval_result: dict, thresholds: dict) -> str:
    lines = [
        "# Figure-of-Speech Classifier — Training Report\n",
        "## Configuration\n",
        "```json",
        str(asdict(cfg)),
        "```\n",
        "## Validation Metrics\n",
        "| Metric | Value |",
        "|---|---|",
    ]
    for k, v in sorted(eval_result.items()):
        if k.startswith("eval_") and isinstance(v, (int, float)):
            lines.append(f"| {k[5:]} | {v:.4f} |")
    lines.append("\n## Tuned Per-Class Thresholds\n")
    lines.append("| Label | Threshold |")
    lines.append("|---|---|")
    for l, t in thresholds.items():
        lines.append(f"| {l} | {t:.2f} |")
    return "\n".join(lines)


# ─── CLI ─────────────────────────────────────────────────

def _parse_args() -> TrainConfig:
    p = argparse.ArgumentParser(description="Train figure-of-speech classifier")
    d = TrainConfig()
    p.add_argument("--data-dir", type=str, default="data")
    p.add_argument("--model", type=str, default=d.model_name)
    p.add_argument("--output", type=str, default=d.output_dir)
    p.add_argument("--epochs", type=int, default=d.epochs)
    p.add_argument("--batch-size", type=int, default=d.batch_size)
    p.add_argument("--eval-batch-size", type=int, default=d.eval_batch_size)
    p.add_argument("--grad-accum", type=int, default=d.grad_accum)
    p.add_argument("--lr", type=float, default=d.learning_rate)
    p.add_argument("--weight-decay", type=float, default=d.weight_decay)
    p.add_argument("--warmup-ratio", type=float, default=d.warmup_ratio)
    p.add_argument("--max-length", type=int, default=d.max_length)
    p.add_argument("--loss", type=str, default=d.loss, choices=["bce", "focal", "asl"])
    p.add_argument("--scheduler", type=str, default=d.lr_scheduler,
                   choices=["linear", "cosine", "constant", "cosine_with_restarts", "polynomial"])
    p.add_argument("--no-class-weights", action="store_true")
    p.add_argument("--no-threshold-search", action="store_true")
    p.add_argument("--no-fp16", action="store_true")
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--patience", type=int, default=d.early_stopping_patience)
    p.add_argument("--seed", type=int, default=d.seed)
    args = p.parse_args()

    cfg = TrainConfig(
        model_name=args.model,
        output_dir=args.output,
        epochs=args.epochs,
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        grad_accum=args.grad_accum,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        max_length=args.max_length,
        loss=args.loss,
        lr_scheduler=args.scheduler,
        use_class_weights=not args.no_class_weights,
        threshold_search=not args.no_threshold_search,
        fp16=not args.no_fp16,
        bf16=args.bf16,
        early_stopping_patience=args.patience,
        seed=args.seed,
    )
    cfg._data_dir = args.data_dir  # type: ignore[attr-defined]
    return cfg


if __name__ == "__main__":
    cfg = _parse_args()
    train(cfg, data_dir=getattr(cfg, "_data_dir", "data"))
