"""
Fine-tune DistilBERT for multi-label figure of speech classification.
Uses HuggingFace Transformers Trainer API.
"""

import os
import sys
import argparse
import numpy as np
import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
)
from sklearn.metrics import f1_score, precision_score, recall_score
from preprocess_dataset import FigureOfSpeechDataset, load_data_from_csv, load_data_from_json


NUM_LABELS = 8
LABEL_NAMES = [
    "Simile", "Metaphor", "Personification", "Alliteration",
    "Anaphora", "Hyperbole", "Oxymoron", "Irony"
]


def compute_metrics(eval_pred):
    """Compute multi-label classification metrics."""
    logits, labels = eval_pred
    probs = torch.sigmoid(torch.tensor(logits)).numpy()
    predictions = (probs > 0.5).astype(int)

    # Micro F1 (global)
    f1_micro = f1_score(labels, predictions, average="micro", zero_division=0)
    # Macro F1 (per-class average)
    f1_macro = f1_score(labels, predictions, average="macro", zero_division=0)
    # Weighted F1
    f1_weighted = f1_score(labels, predictions, average="weighted", zero_division=0)
    # Per-class F1
    f1_per_class = f1_score(labels, predictions, average=None, zero_division=0)

    precision = precision_score(labels, predictions, average="micro", zero_division=0)
    recall = recall_score(labels, predictions, average="micro", zero_division=0)

    metrics = {
        "f1_micro": f1_micro,
        "f1_macro": f1_macro,
        "f1_weighted": f1_weighted,
        "precision": precision,
        "recall": recall,
    }

    # Add per-class F1
    for i, label_name in enumerate(LABEL_NAMES):
        if i < len(f1_per_class):
            metrics[f"f1_{label_name.lower()}"] = f1_per_class[i]

    return metrics


def train(
    data_dir: str = "data",
    model_name: str = "distilbert-base-uncased",
    output_dir: str = "../backend/saved_models/classifier",
    epochs: int = 10,
    batch_size: int = 16,
    learning_rate: float = 2e-5,
    max_length: int = 256,
    warmup_steps: int = 100,
    weight_decay: float = 0.01,
):
    """
    Fine-tune DistilBERT for multi-label classification.
    """
    print(f"{'='*60}")
    print(f"Figure of Speech Classifier Training")
    print(f"{'='*60}")
    print(f"Model:          {model_name}")
    print(f"Data directory:  {data_dir}")
    print(f"Output:          {output_dir}")
    print(f"Epochs:          {epochs}")
    print(f"Batch size:      {batch_size}")
    print(f"Learning rate:   {learning_rate}")
    print(f"Max length:      {max_length}")
    print(f"Device:          {'cuda' if torch.cuda.is_available() else 'cpu'}")
    print(f"{'='*60}\n")

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # Load data
    json_path = os.path.join(data_dir, "dataset.json")
    if os.path.exists(json_path):
        data = load_data_from_json(json_path)
        train_data = data["train"]
        val_data = data["val"]
    else:
        train_data = load_data_from_csv(os.path.join(data_dir, "train.csv"))
        val_data = load_data_from_csv(os.path.join(data_dir, "val.csv"))

    train_dataset = FigureOfSpeechDataset(train_data, tokenizer, max_length)
    val_dataset = FigureOfSpeechDataset(val_data, tokenizer, max_length)

    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples:   {len(val_dataset)}\n")

    # Load model
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=NUM_LABELS,
        problem_type="multi_label_classification",
    )

    # Training arguments
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=learning_rate,
        warmup_steps=warmup_steps,
        weight_decay=weight_decay,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1_micro",
        greater_is_better=True,
        logging_dir=os.path.join(output_dir, "logs"),
        logging_steps=50,
        save_total_limit=3,
        report_to="none",  # Disable wandb/mlflow
        fp16=torch.cuda.is_available(),
        dataloader_num_workers=0,  # Windows compatibility
    )

    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
    )

    # Train
    print("Starting training...\n")
    train_result = trainer.train()

    # Save best model + tokenizer
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    # Final evaluation
    print("\n" + "="*60)
    print("Final Evaluation on Validation Set")
    print("="*60)
    eval_result = trainer.evaluate()
    for key, value in sorted(eval_result.items()):
        if key.startswith("eval_"):
            print(f"  {key[5:]:20s}: {value:.4f}")

    print(f"\n✓ Model saved to: {os.path.abspath(output_dir)}")
    print(f"✓ Training complete!")

    return eval_result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train figure of speech classifier")
    parser.add_argument("--data-dir", type=str, default="data", help="Path to data directory")
    parser.add_argument("--model", type=str, default="distilbert-base-uncased", help="Base model name")
    parser.add_argument("--output", type=str, default="../backend/saved_models/classifier", help="Output directory")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size")
    parser.add_argument("--lr", type=float, default=2e-5, help="Learning rate")
    parser.add_argument("--max-length", type=int, default=256, help="Max sequence length")

    args = parser.parse_args()

    train(
        data_dir=args.data_dir,
        model_name=args.model,
        output_dir=args.output,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        max_length=args.max_length,
    )
