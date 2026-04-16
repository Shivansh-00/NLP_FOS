"""
Evaluation script for figure of speech classifier.
Generates classification report, confusion matrix, and per-class analysis.
"""

import os
import sys
import argparse
import json
import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from sklearn.metrics import (
    classification_report,
    f1_score,
    multilabel_confusion_matrix,
)
from preprocess_dataset import load_data_from_csv, load_data_from_json, FigureOfSpeechDataset
from torch.utils.data import DataLoader


LABEL_NAMES = [
    "Simile", "Metaphor", "Personification", "Alliteration",
    "Anaphora", "Hyperbole", "Oxymoron", "Irony"
]


def evaluate(
    model_path: str = "../backend/saved_models/classifier",
    data_dir: str = "data",
    batch_size: int = 16,
    threshold: float = 0.5,
):
    """
    Evaluate the trained classifier on test data.
    """
    print(f"{'='*60}")
    print(f"Model Evaluation")
    print(f"{'='*60}")
    print(f"Model:     {model_path}")
    print(f"Data:      {data_dir}")
    print(f"Threshold: {threshold}")
    print(f"{'='*60}\n")

    # Load model & tokenizer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path).to(device)
    model.eval()

    # Load test data
    json_path = os.path.join(data_dir, "dataset.json")
    if os.path.exists(json_path):
        data = load_data_from_json(json_path)
        test_data = data["test"]
    else:
        test_data = load_data_from_csv(os.path.join(data_dir, "test.csv"))

    test_dataset = FigureOfSpeechDataset(test_data, tokenizer)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    # Run inference
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"]

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            probs = torch.sigmoid(outputs.logits).cpu().numpy()
            preds = (probs > threshold).astype(int)

            all_preds.append(preds)
            all_labels.append(labels.numpy())

    all_preds = np.vstack(all_preds)
    all_labels = np.vstack(all_labels)

    # Classification report
    print("Classification Report:")
    print("=" * 60)
    report = classification_report(
        all_labels, all_preds,
        target_names=LABEL_NAMES,
        zero_division=0,
        digits=4,
    )
    print(report)

    # Overall metrics
    f1_micro = f1_score(all_labels, all_preds, average="micro", zero_division=0)
    f1_macro = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    f1_weighted = f1_score(all_labels, all_preds, average="weighted", zero_division=0)

    print(f"\nOverall Metrics:")
    print(f"  F1 Micro:    {f1_micro:.4f}")
    print(f"  F1 Macro:    {f1_macro:.4f}")
    print(f"  F1 Weighted: {f1_weighted:.4f}")

    # Per-class confusion matrix
    print(f"\nPer-Class Confusion (TP / FP / FN / TN):")
    print("-" * 60)
    mcm = multilabel_confusion_matrix(all_labels, all_preds)
    for i, label in enumerate(LABEL_NAMES):
        tn, fp, fn, tp = mcm[i].ravel()
        print(f"  {label:20s}  TP={tp:4d}  FP={fp:4d}  FN={fn:4d}  TN={tn:4d}")

    # Save results
    results = {
        "f1_micro": float(f1_micro),
        "f1_macro": float(f1_macro),
        "f1_weighted": float(f1_weighted),
        "threshold": threshold,
        "test_samples": len(test_data),
        "per_class": {},
    }
    f1_per_class = f1_score(all_labels, all_preds, average=None, zero_division=0)
    for i, label in enumerate(LABEL_NAMES):
        results["per_class"][label] = float(f1_per_class[i])

    results_path = os.path.join(data_dir, "evaluation_results.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n✓ Results saved to: {os.path.abspath(results_path)}")

    return results


def predict_single(text: str, model_path: str = "../backend/saved_models/classifier", threshold: float = 0.5):
    """Predict figures of speech for a single text."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path).to(device)
    model.eval()

    inputs = tokenizer(text, return_tensors="pt", max_length=256, truncation=True, padding=True).to(device)

    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.sigmoid(outputs.logits).squeeze().cpu().numpy()

    print(f"\nText: \"{text}\"")
    print(f"\nPredictions:")
    print("-" * 40)
    for i, label in enumerate(LABEL_NAMES):
        conf = float(probs[i])
        marker = "✓" if conf >= threshold else " "
        bar = "█" * int(conf * 20) + "░" * (20 - int(conf * 20))
        print(f"  {marker} {label:20s} {bar} {conf:.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="../backend/saved_models/classifier")
    parser.add_argument("--data", default="data")
    parser.add_argument("--predict", type=str, default=None, help="Predict on a single text")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    if args.predict:
        predict_single(args.predict, args.model, args.threshold)
    else:
        evaluate(args.model, args.data, threshold=args.threshold)
