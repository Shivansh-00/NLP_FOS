"""
Comprehensive evaluation for the figure-of-speech classifier.

Outputs:
    * sklearn classification_report (per-class P/R/F1).
    * Per-class threshold tuning + tuned report.
    * Per-class ROC AUC, PR AUC (when supported).
    * Multi-label confusion matrix.
    * Top-K false-positive / false-negative error samples (qualitative).
    * Markdown evaluation report `EVALUATION_REPORT.md`.
    * Single-text prediction mode (`--predict "..."`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    f1_score,
    multilabel_confusion_matrix,
    roc_auc_score,
)
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from config import LABEL_NAMES
from preprocess_dataset import FigureOfSpeechDataset, load_split
from utils import banner, get_logger, save_json

log = get_logger("evaluate")


def _safe_auc(y_true: np.ndarray, y_score: np.ndarray, fn) -> float:
    try:
        return float(fn(y_true, y_score))
    except ValueError:
        return float("nan")


def _load_thresholds(model_path: Path) -> dict[str, float] | None:
    p = model_path / "thresholds.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return None


def _apply_thresholds(probs: np.ndarray, thresholds: list[float]) -> np.ndarray:
    out = np.zeros_like(probs, dtype=int)
    for i, t in enumerate(thresholds):
        out[:, i] = (probs[:, i] > t).astype(int)
    return out


def _topk_errors(
    texts: list[str],
    probs: np.ndarray,
    labels: np.ndarray,
    k: int = 5,
) -> dict:
    out: dict = {l: {"false_positives": [], "false_negatives": []} for l in LABEL_NAMES}
    for i, name in enumerate(LABEL_NAMES):
        # FP: predicted high, label 0
        fp_idx = np.where(labels[:, i] == 0)[0]
        fp_idx = fp_idx[np.argsort(-probs[fp_idx, i])][:k]
        out[name]["false_positives"] = [
            {"text": texts[j], "prob": float(probs[j, i])} for j in fp_idx
        ]
        # FN: predicted low, label 1
        fn_idx = np.where(labels[:, i] == 1)[0]
        fn_idx = fn_idx[np.argsort(probs[fn_idx, i])][:k]
        out[name]["false_negatives"] = [
            {"text": texts[j], "prob": float(probs[j, i])} for j in fn_idx
        ]
    return out


def evaluate(
    model_path: str = "../backend/saved_models/classifier",
    data_dir: str = "data",
    batch_size: int = 32,
    threshold: float = 0.5,
    use_tuned_thresholds: bool = True,
) -> dict:
    log.info(banner("Classifier Evaluation"))
    log.info(f"Model:           {model_path}")
    log.info(f"Data:            {data_dir}")

    model_path_p = Path(model_path)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path).to(device)
    model.eval()

    test_data = load_split(data_dir, "test")
    test_ds = FigureOfSpeechDataset(test_data, tokenizer, max_length=192)
    loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    all_probs, all_labels = [], []
    with torch.no_grad():
        for batch in loader:
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            out = model(input_ids=ids, attention_mask=mask)
            probs = torch.sigmoid(out.logits).cpu().numpy()
            all_probs.append(probs)
            all_labels.append(batch["labels"].numpy())
    probs = np.vstack(all_probs)
    labels = np.vstack(all_labels).astype(int)
    texts = [r["text"] for r in test_data]

    # Default-threshold report
    log.info(banner(f"Classification Report @ threshold={threshold}", "-"))
    preds = (probs > threshold).astype(int)
    report = classification_report(
        labels, preds, target_names=LABEL_NAMES, zero_division=0, digits=4
    )
    log.info("\n" + report)

    metrics = {
        "f1_micro": float(f1_score(labels, preds, average="micro", zero_division=0)),
        "f1_macro": float(f1_score(labels, preds, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(labels, preds, average="weighted", zero_division=0)),
    }

    # Tuned-threshold report
    tuned = _load_thresholds(model_path_p) if use_tuned_thresholds else None
    if tuned:
        thresholds = [tuned.get(l, 0.5) for l in LABEL_NAMES]
        tuned_preds = _apply_thresholds(probs, thresholds)
        log.info(banner("Classification Report @ tuned thresholds", "-"))
        log.info("\n" + classification_report(
            labels, tuned_preds, target_names=LABEL_NAMES, zero_division=0, digits=4
        ))
        metrics["f1_macro_tuned"] = float(
            f1_score(labels, tuned_preds, average="macro", zero_division=0)
        )
        metrics["f1_micro_tuned"] = float(
            f1_score(labels, tuned_preds, average="micro", zero_division=0)
        )

    # AUC metrics
    log.info(banner("Per-Class AUC", "-"))
    per_class: dict = {}
    for i, name in enumerate(LABEL_NAMES):
        roc = _safe_auc(labels[:, i], probs[:, i], roc_auc_score)
        ap = _safe_auc(labels[:, i], probs[:, i], average_precision_score)
        f1_i = float(f1_score(labels[:, i], preds[:, i], zero_division=0))
        per_class[name] = {"f1": f1_i, "roc_auc": roc, "pr_auc": ap}
        log.info(f"  {name:16s}  F1={f1_i:.3f}  ROC-AUC={roc:.3f}  PR-AUC={ap:.3f}")
    metrics["per_class"] = per_class

    # Confusion matrix
    log.info(banner("Per-Class Confusion (TP / FP / FN / TN)", "-"))
    mcm = multilabel_confusion_matrix(labels, preds)
    confusion = {}
    for i, name in enumerate(LABEL_NAMES):
        tn, fp, fn, tp = mcm[i].ravel()
        confusion[name] = {"tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn)}
        log.info(f"  {name:16s} TP={tp:4d} FP={fp:4d} FN={fn:4d} TN={tn:4d}")
    metrics["confusion"] = confusion

    # Top-K error samples
    errors = _topk_errors(texts, probs, labels, k=5)
    metrics["top_errors"] = errors

    # Persist
    out_path = Path(data_dir) / "evaluation_results.json"
    save_json(metrics, out_path)
    log.info(f"\n✓ Results saved to: {out_path.resolve()}")

    # Markdown
    md_path = Path(data_dir) / "EVALUATION_REPORT.md"
    md_path.write_text(_build_md(metrics, report), encoding="utf-8")
    log.info(f"✓ Report saved to:  {md_path.resolve()}")
    return metrics


def _build_md(metrics: dict, report_text: str) -> str:
    lines = [
        "# Figure-of-Speech Classifier — Evaluation Report\n",
        "## Overall metrics\n",
        f"- **F1 micro**: {metrics.get('f1_micro', 0):.4f}",
        f"- **F1 macro**: {metrics.get('f1_macro', 0):.4f}",
        f"- **F1 weighted**: {metrics.get('f1_weighted', 0):.4f}",
    ]
    if "f1_macro_tuned" in metrics:
        lines.append(f"- **F1 macro (tuned)**: {metrics['f1_macro_tuned']:.4f}")
        lines.append(f"- **F1 micro (tuned)**: {metrics['f1_micro_tuned']:.4f}")
    lines += [
        "\n## Classification report\n",
        "```",
        report_text,
        "```\n",
        "## Per-class AUC\n",
        "| Label | F1 | ROC-AUC | PR-AUC |",
        "|---|---|---|---|",
    ]
    for name, d in metrics.get("per_class", {}).items():
        lines.append(f"| {name} | {d['f1']:.3f} | {d['roc_auc']:.3f} | {d['pr_auc']:.3f} |")
    lines.append("\n## Confusion matrix\n")
    lines.append("| Label | TP | FP | FN | TN |")
    lines.append("|---|---|---|---|---|")
    for name, d in metrics.get("confusion", {}).items():
        lines.append(f"| {name} | {d['tp']} | {d['fp']} | {d['fn']} | {d['tn']} |")
    return "\n".join(lines)


# ─── Single-text prediction ─────────────────────────────

def predict_single(
    text: str,
    model_path: str = "../backend/saved_models/classifier",
    threshold: float = 0.5,
):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path).to(device)
    model.eval()
    tuned = _load_thresholds(Path(model_path))

    inputs = tokenizer(
        text, return_tensors="pt", max_length=192, truncation=True, padding=True
    ).to(device)
    with torch.no_grad():
        probs = torch.sigmoid(model(**inputs).logits).squeeze(0).cpu().numpy()

    print(f"\nText: \"{text}\"\nPredictions:")
    print("-" * 56)
    for i, label in enumerate(LABEL_NAMES):
        t = tuned.get(label, threshold) if tuned else threshold
        conf = float(probs[i])
        marker = "✓" if conf >= t else " "
        bar = "█" * int(conf * 24) + "░" * (24 - int(conf * 24))
        print(f"  {marker} {label:16s} {bar} {conf:.3f} (t={t:.2f})")


# ─── CLI ────────────────────────────────────────────────

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="../backend/saved_models/classifier")
    p.add_argument("--data", default="data")
    p.add_argument("--predict", type=str, default=None)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--no-tuned", action="store_true")
    args = p.parse_args()

    if args.predict:
        predict_single(args.predict, args.model, args.threshold)
    else:
        evaluate(args.model, args.data, threshold=args.threshold,
                 use_tuned_thresholds=not args.no_tuned)
