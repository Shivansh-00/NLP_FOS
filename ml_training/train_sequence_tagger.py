"""
Train a sequence tagger (token classification) for figure of speech span detection.
Uses DistilBERT with BIO tagging scheme.
"""

import os
import json
import argparse
import random
import torch
import numpy as np
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForTokenClassification,
)
from torch.utils.data import Dataset
from sklearn.metrics import classification_report


# BIO labels for each figure of speech
BIO_LABELS = [
    "O",            # Outside any figure
    "B-SIMILE",     "I-SIMILE",
    "B-METAPHOR",   "I-METAPHOR",
    "B-PERSON",     "I-PERSON",     # Personification
    "B-ALLITER",    "I-ALLITER",    # Alliteration
    "B-HYPER",      "I-HYPER",      # Hyperbole
    "B-OXYMORON",   "I-OXYMORON",
    "B-IRONY",      "I-IRONY",
]

LABEL2ID = {label: i for i, label in enumerate(BIO_LABELS)}
ID2LABEL = {i: label for i, label in enumerate(BIO_LABELS)}


# ─── Synthetic BIO-tagged data ────────────────────────────

TAGGED_EXAMPLES = [
    {
        "tokens": ["She", "was", "as", "brave", "as", "a", "lion", "."],
        "labels": ["O", "O", "B-SIMILE", "I-SIMILE", "I-SIMILE", "I-SIMILE", "I-SIMILE", "O"],
    },
    {
        "tokens": ["He", "ran", "like", "the", "wind", "."],
        "labels": ["O", "O", "B-SIMILE", "I-SIMILE", "I-SIMILE", "O"],
    },
    {
        "tokens": ["Time", "is", "money", "."],
        "labels": ["B-METAPHOR", "I-METAPHOR", "I-METAPHOR", "O"],
    },
    {
        "tokens": ["The", "world", "is", "a", "stage", "."],
        "labels": ["B-METAPHOR", "I-METAPHOR", "I-METAPHOR", "I-METAPHOR", "I-METAPHOR", "O"],
    },
    {
        "tokens": ["The", "wind", "whispered", "through", "the", "trees", "."],
        "labels": ["B-PERSON", "I-PERSON", "I-PERSON", "I-PERSON", "I-PERSON", "I-PERSON", "O"],
    },
    {
        "tokens": ["The", "sun", "smiled", "down", "."],
        "labels": ["B-PERSON", "I-PERSON", "I-PERSON", "I-PERSON", "O"],
    },
    {
        "tokens": ["Peter", "Piper", "picked", "a", "peck", "of", "peppers", "."],
        "labels": ["B-ALLITER", "I-ALLITER", "I-ALLITER", "O", "B-ALLITER", "O", "I-ALLITER", "O"],
    },
    {
        "tokens": ["I", "told", "you", "a", "million", "times", "."],
        "labels": ["O", "O", "O", "B-HYPER", "I-HYPER", "I-HYPER", "O"],
    },
    {
        "tokens": ["The", "deafening", "silence", "filled", "the", "room", "."],
        "labels": ["O", "B-OXYMORON", "I-OXYMORON", "O", "O", "O", "O"],
    },
    {
        "tokens": ["The", "cat", "sat", "on", "the", "mat", "."],
        "labels": ["O", "O", "O", "O", "O", "O", "O"],
    },
    {
        "tokens": ["She", "walked", "to", "the", "store", "."],
        "labels": ["O", "O", "O", "O", "O", "O"],
    },
    {
        "tokens": ["His", "heart", "is", "a", "stone", "."],
        "labels": ["B-METAPHOR", "I-METAPHOR", "I-METAPHOR", "I-METAPHOR", "I-METAPHOR", "O"],
    },
    {
        "tokens": ["Oh", "great", ",", "another", "rainy", "day", "."],
        "labels": ["B-IRONY", "I-IRONY", "I-IRONY", "I-IRONY", "I-IRONY", "I-IRONY", "O"],
    },
    {
        "tokens": ["Her", "eyes", "sparkled", "like", "diamonds", "."],
        "labels": ["O", "O", "O", "B-SIMILE", "I-SIMILE", "O"],
    },
    {
        "tokens": ["I", "could", "eat", "a", "horse", "."],
        "labels": ["B-HYPER", "I-HYPER", "I-HYPER", "I-HYPER", "I-HYPER", "O"],
    },
]


class SequenceTaggingDataset(Dataset):
    """PyTorch Dataset for token classification."""

    def __init__(self, examples: list[dict], tokenizer, max_length: int = 128):
        self.examples = examples
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        example = self.examples[idx]
        tokens = example["tokens"]
        labels = example["labels"]

        # Tokenize with word-level alignment
        tokenized = self.tokenizer(
            tokens,
            is_split_into_words=True,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        # Align labels with sub-word tokens
        word_ids = tokenized.word_ids()
        aligned_labels = []
        previous_word_idx = None

        for word_idx in word_ids:
            if word_idx is None:
                aligned_labels.append(-100)  # Special tokens
            elif word_idx != previous_word_idx:
                # First token of a word
                if word_idx < len(labels):
                    aligned_labels.append(LABEL2ID.get(labels[word_idx], 0))
                else:
                    aligned_labels.append(0)
            else:
                # Sub-word token: use I- tag if the word has a B- tag
                if word_idx < len(labels):
                    label = labels[word_idx]
                    if label.startswith("B-"):
                        aligned_labels.append(LABEL2ID.get("I-" + label[2:], 0))
                    else:
                        aligned_labels.append(LABEL2ID.get(label, 0))
                else:
                    aligned_labels.append(0)
            previous_word_idx = word_idx

        return {
            "input_ids": tokenized["input_ids"].squeeze(),
            "attention_mask": tokenized["attention_mask"].squeeze(),
            "labels": torch.tensor(aligned_labels, dtype=torch.long),
        }


def augment_data(examples: list[dict], multiplier: int = 20) -> list[dict]:
    """Augment the small dataset by creating variations."""
    augmented = list(examples)

    for _ in range(multiplier):
        for example in examples:
            tokens = list(example["tokens"])
            labels = list(example["labels"])

            # Random swap of non-tagged words
            non_tagged = [i for i, l in enumerate(labels) if l == "O" and tokens[i].isalpha()]
            if len(non_tagged) >= 2:
                i, j = random.sample(non_tagged, 2)
                tokens[i], tokens[j] = tokens[j], tokens[i]

            augmented.append({"tokens": tokens, "labels": labels})

    random.shuffle(augmented)
    return augmented


def train_sequence_tagger(
    output_dir: str = "../backend/saved_models/sequence_tagger",
    model_name: str = "distilbert-base-uncased",
    epochs: int = 15,
    batch_size: int = 8,
    learning_rate: float = 3e-5,
):
    """Train the sequence tagger."""
    print(f"{'='*60}")
    print(f"Sequence Tagger Training (Token Classification)")
    print(f"{'='*60}")

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # Augment data
    all_data = augment_data(TAGGED_EXAMPLES, multiplier=30)
    split = int(len(all_data) * 0.8)
    train_data = all_data[:split]
    val_data = all_data[split:]

    print(f"Train samples: {len(train_data)}")
    print(f"Val samples:   {len(val_data)}")

    train_dataset = SequenceTaggingDataset(train_data, tokenizer)
    val_dataset = SequenceTaggingDataset(val_data, tokenizer)

    # Model
    model = AutoModelForTokenClassification.from_pretrained(
        model_name,
        num_labels=len(BIO_LABELS),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    data_collator = DataCollatorForTokenClassification(tokenizer)

    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=learning_rate,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        save_total_limit=2,
        logging_steps=20,
        report_to="none",
        dataloader_num_workers=0,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
    )

    trainer.train()
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    print(f"\n✓ Sequence tagger saved to: {os.path.abspath(output_dir)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="../backend/saved_models/sequence_tagger")
    parser.add_argument("--model", default="distilbert-base-uncased")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-5)
    args = parser.parse_args()

    train_sequence_tagger(
        output_dir=args.output,
        model_name=args.model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
    )
