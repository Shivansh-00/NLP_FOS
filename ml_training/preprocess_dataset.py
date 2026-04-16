"""
Dataset preprocessing for figure of speech classification.
Handles tokenization, encoding, and DataLoader creation.
"""

import csv
import json
import os
from typing import Optional
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer


class FigureOfSpeechDataset(Dataset):
    """PyTorch Dataset for figure of speech multi-label classification."""

    LABEL_NAMES = [
        "Simile", "Metaphor", "Personification", "Alliteration",
        "Anaphora", "Hyperbole", "Oxymoron", "Irony"
    ]

    def __init__(self, data: list[dict], tokenizer, max_length: int = 256):
        self.data = data
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        text = item["text"]

        # Tokenize
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        # Build label tensor
        labels = torch.tensor(
            [float(item.get(label, 0)) for label in self.LABEL_NAMES],
            dtype=torch.float,
        )

        return {
            "input_ids": encoding["input_ids"].squeeze(),
            "attention_mask": encoding["attention_mask"].squeeze(),
            "labels": labels,
        }


def load_data_from_csv(filepath: str) -> list[dict]:
    """Load data from CSV file."""
    data = []
    with open(filepath, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            # Convert label columns to int
            for label in FigureOfSpeechDataset.LABEL_NAMES:
                if label in row:
                    row[label] = int(row[label])
            data.append(row)
    return data


def load_data_from_json(filepath: str) -> dict:
    """Load data from JSON file."""
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


def create_dataloaders(
    data_dir: str = "data",
    model_name: str = "distilbert-base-uncased",
    batch_size: int = 16,
    max_length: int = 256,
) -> tuple[DataLoader, DataLoader, DataLoader, AutoTokenizer]:
    """
    Create train, validation, and test DataLoaders.

    Returns:
        (train_loader, val_loader, test_loader, tokenizer)
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # Try JSON first, then CSV
    json_path = os.path.join(data_dir, "dataset.json")
    if os.path.exists(json_path):
        data = load_data_from_json(json_path)
        train_data = data["train"]
        val_data = data["val"]
        test_data = data["test"]
    else:
        train_data = load_data_from_csv(os.path.join(data_dir, "train.csv"))
        val_data = load_data_from_csv(os.path.join(data_dir, "val.csv"))
        test_data = load_data_from_csv(os.path.join(data_dir, "test.csv"))

    train_dataset = FigureOfSpeechDataset(train_data, tokenizer, max_length)
    val_dataset = FigureOfSpeechDataset(val_data, tokenizer, max_length)
    test_dataset = FigureOfSpeechDataset(test_data, tokenizer, max_length)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    print(f"✓ Data loaded:")
    print(f"  Train: {len(train_dataset)} samples")
    print(f"  Val:   {len(val_dataset)} samples")
    print(f"  Test:  {len(test_dataset)} samples")

    return train_loader, val_loader, test_loader, tokenizer


if __name__ == "__main__":
    train_loader, val_loader, test_loader, tokenizer = create_dataloaders()

    # Print a sample batch
    batch = next(iter(train_loader))
    print(f"\nSample batch:")
    print(f"  input_ids shape: {batch['input_ids'].shape}")
    print(f"  attention_mask shape: {batch['attention_mask'].shape}")
    print(f"  labels shape: {batch['labels'].shape}")
    print(f"  Sample labels: {batch['labels'][0]}")
