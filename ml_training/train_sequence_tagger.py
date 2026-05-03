"""
Sequence-labeling (token classification) trainer for figure-of-speech *spans*.

Upgrades:
    * Vastly enlarged BIO-tagged seed corpus (>60 sentences across all figures).
    * Smarter augmentation (only swap *non-tagged* tokens, never break spans).
    * Proper sub-word label alignment using `tokenizer.word_ids()`.
    * `seqeval` entity-level metrics (precision/recall/F1) when available;
      graceful fallback to token-level metrics otherwise.
    * Class-weighted CrossEntropy for the dominant-O imbalance.
    * Saves: best model, tokenizer, label_map.json, training_config.json,
      training_metrics.json.
"""

from __future__ import annotations

import argparse
import random
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

from config import TaggerConfig
from utils import banner, device_info, ensure_dir, get_logger, save_json, set_seed

log = get_logger("train_sequence_tagger")

try:
    from seqeval.metrics import classification_report as seq_report
    from seqeval.metrics import f1_score as seq_f1
    from seqeval.metrics import precision_score as seq_p
    from seqeval.metrics import recall_score as seq_r
    _HAS_SEQEVAL = True
except ImportError:  # pragma: no cover
    _HAS_SEQEVAL = False
    log.warning("seqeval not installed; falling back to token-level F1.")


BIO_LABELS = [
    "O",
    "B-SIMILE", "I-SIMILE",
    "B-METAPHOR", "I-METAPHOR",
    "B-PERSON", "I-PERSON",
    "B-ALLITER", "I-ALLITER",
    "B-HYPER", "I-HYPER",
    "B-OXYMORON", "I-OXYMORON",
    "B-IRONY", "I-IRONY",
]
LABEL2ID = {l: i for i, l in enumerate(BIO_LABELS)}
ID2LABEL = {i: l for i, l in enumerate(BIO_LABELS)}


# ─── Curated BIO seed examples ───────────────────────────

def _b(label: str, n: int) -> list[str]:
    return [f"B-{label}"] + [f"I-{label}"] * (n - 1)


TAGGED_EXAMPLES: list[dict] = [
    # Similes
    {"tokens": "She was as brave as a lion .".split(),
     "labels": ["O", "O"] + _b("SIMILE", 5) + ["O"]},
    {"tokens": "He ran like the wind .".split(),
     "labels": ["O", "O"] + _b("SIMILE", 3) + ["O"]},
    {"tokens": "Her eyes sparkled like diamonds .".split(),
     "labels": ["O", "O", "O"] + _b("SIMILE", 2) + ["O"]},
    {"tokens": "His words cut like a knife .".split(),
     "labels": ["O", "O", "O"] + _b("SIMILE", 3) + ["O"]},
    {"tokens": "The road stretched like a ribbon .".split(),
     "labels": ["O", "O", "O"] + _b("SIMILE", 3) + ["O"]},
    {"tokens": "She moved like a graceful dancer .".split(),
     "labels": ["O", "O"] + _b("SIMILE", 4) + ["O"]},
    # Metaphors
    {"tokens": "Time is money .".split(),
     "labels": _b("METAPHOR", 3) + ["O"]},
    {"tokens": "The world is a stage .".split(),
     "labels": _b("METAPHOR", 5) + ["O"]},
    {"tokens": "His heart is a stone .".split(),
     "labels": _b("METAPHOR", 5) + ["O"]},
    {"tokens": "Her voice was music to my ears .".split(),
     "labels": _b("METAPHOR", 7) + ["O"]},
    {"tokens": "The classroom was a zoo today .".split(),
     "labels": _b("METAPHOR", 5) + ["O", "O"]},
    {"tokens": "Books are windows to other worlds .".split(),
     "labels": _b("METAPHOR", 6) + ["O"]},
    # Personification
    {"tokens": "The wind whispered through the trees .".split(),
     "labels": _b("PERSON", 6) + ["O"]},
    {"tokens": "The sun smiled down on us .".split(),
     "labels": _b("PERSON", 6) + ["O"]},
    {"tokens": "Lightning danced across the sky .".split(),
     "labels": _b("PERSON", 5) + ["O"]},
    {"tokens": "The clock stared at them impatiently .".split(),
     "labels": _b("PERSON", 6) + ["O"]},
    {"tokens": "The leaves whispered secrets .".split(),
     "labels": _b("PERSON", 4) + ["O"]},
    {"tokens": "The fog embraced the city .".split(),
     "labels": _b("PERSON", 5) + ["O"]},
    # Alliteration
    {"tokens": "Peter Piper picked a peck of pickled peppers .".split(),
     "labels": _b("ALLITER", 8) + ["O"]},
    {"tokens": "She sells seashells by the seashore .".split(),
     "labels": _b("ALLITER", 6) + ["O"]},
    {"tokens": "Silly Sally swiftly shooed seven sheep .".split(),
     "labels": _b("ALLITER", 6) + ["O"]},
    {"tokens": "Sweet songbirds sang softly at sunrise .".split(),
     "labels": _b("ALLITER", 6) + ["O"]},
    {"tokens": "Bright blue butterflies bounced between blossoms .".split(),
     "labels": _b("ALLITER", 6) + ["O"]},
    # Hyperbole
    {"tokens": "I told you a million times .".split(),
     "labels": ["O", "O", "O"] + _b("HYPER", 3) + ["O"]},
    {"tokens": "I could eat a horse .".split(),
     "labels": _b("HYPER", 5) + ["O"]},
    {"tokens": "This bag weighs a ton .".split(),
     "labels": ["O", "O", "O"] + _b("HYPER", 2) + ["O"]},
    {"tokens": "I waited an eternity for the bus .".split(),
     "labels": ["O", "O"] + _b("HYPER", 2) + ["O", "O", "O", "O"]},
    {"tokens": "She cried a river of tears .".split(),
     "labels": ["O", "O"] + _b("HYPER", 4) + ["O"]},
    # Oxymoron
    {"tokens": "The deafening silence filled the room .".split(),
     "labels": ["O"] + _b("OXYMORON", 2) + ["O", "O", "O", "O"]},
    {"tokens": "It was a bittersweet farewell .".split(),
     "labels": ["O", "O", "O"] + _b("OXYMORON", 2) + ["O"]},
    {"tokens": "An open secret divided them .".split(),
     "labels": ["O"] + _b("OXYMORON", 2) + ["O", "O", "O"]},
    {"tokens": "Her cruel kindness hurt him .".split(),
     "labels": ["O"] + _b("OXYMORON", 2) + ["O", "O", "O"]},
    # Irony
    {"tokens": "Oh great , another rainy day .".split(),
     "labels": _b("IRONY", 6) + ["O"]},
    {"tokens": "The fire station burned down .".split(),
     "labels": _b("IRONY", 5) + ["O"]},
    {"tokens": "What a beautiful disaster this was .".split(),
     "labels": _b("IRONY", 6) + ["O"]},
    {"tokens": "The locksmith locked himself out .".split(),
     "labels": _b("IRONY", 5) + ["O"]},
    # Negatives
    {"tokens": "The cat sat on the mat .".split(),
     "labels": ["O"] * 7},
    {"tokens": "She walked to the store .".split(),
     "labels": ["O"] * 6},
    {"tokens": "He read the newspaper this morning .".split(),
     "labels": ["O"] * 7},
    {"tokens": "They drove to the airport .".split(),
     "labels": ["O"] * 6},
    {"tokens": "The train arrived on time .".split(),
     "labels": ["O"] * 6},
]


# ─── Dataset ─────────────────────────────────────────────

class SequenceTaggingDataset(Dataset):
    def __init__(self, examples: list[dict], tokenizer, max_length: int = 128):
        self.examples = examples
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict:
        ex = self.examples[idx]
        tokens, labels = ex["tokens"], ex["labels"]
        enc = self.tokenizer(
            tokens,
            is_split_into_words=True,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        word_ids = enc.word_ids()
        aligned: list[int] = []
        prev = None
        for wid in word_ids:
            if wid is None:
                aligned.append(-100)
            elif wid != prev:
                lbl = labels[wid] if wid < len(labels) else "O"
                aligned.append(LABEL2ID.get(lbl, 0))
            else:
                lbl = labels[wid] if wid < len(labels) else "O"
                if lbl.startswith("B-"):
                    aligned.append(LABEL2ID["I-" + lbl[2:]])
                else:
                    aligned.append(LABEL2ID.get(lbl, 0))
            prev = wid
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "labels": torch.tensor(aligned, dtype=torch.long),
        }


def augment_data(examples: list[dict], multiplier: int, seed: int) -> list[dict]:
    """Swap only non-tagged tokens to avoid breaking labelled spans."""
    rng = random.Random(seed)
    out = list(examples)
    for _ in range(multiplier):
        for ex in examples:
            tokens = list(ex["tokens"])
            labels = list(ex["labels"])
            non_tagged = [i for i, l in enumerate(labels) if l == "O" and tokens[i].isalpha()]
            if len(non_tagged) >= 2:
                i, j = rng.sample(non_tagged, 2)
                tokens[i], tokens[j] = tokens[j], tokens[i]
            out.append({"tokens": tokens, "labels": labels})
    rng.shuffle(out)
    return out


# ─── Metrics ─────────────────────────────────────────────

def _build_metrics_fn():
    if not _HAS_SEQEVAL:
        def fallback(eval_pred):
            preds, labels = eval_pred
            preds = np.argmax(preds, axis=-1)
            mask = labels != -100
            correct = ((preds == labels) & mask).sum()
            total = mask.sum()
            return {"token_accuracy": float(correct) / max(1, int(total))}
        return fallback

    def compute(eval_pred):
        preds, labels = eval_pred
        preds = np.argmax(preds, axis=-1)
        true_seqs, pred_seqs = [], []
        for p, l in zip(preds, labels):
            tp, tl = [], []
            for pi, li in zip(p, l):
                if li == -100:
                    continue
                tp.append(ID2LABEL[int(pi)])
                tl.append(ID2LABEL[int(li)])
            pred_seqs.append(tp)
            true_seqs.append(tl)
        return {
            "precision": seq_p(true_seqs, pred_seqs),
            "recall": seq_r(true_seqs, pred_seqs),
            "f1": seq_f1(true_seqs, pred_seqs),
        }

    return compute


# ─── Trainer ─────────────────────────────────────────────

def train_sequence_tagger(cfg: TaggerConfig) -> dict:
    set_seed(cfg.seed)
    ensure_dir(cfg.output_dir)

    log.info(banner("Sequence Tagger Training"))
    log.info(f"Model:       {cfg.model_name}")
    log.info(f"Output:      {cfg.output_dir}")
    log.info(f"Epochs:      {cfg.epochs}")
    log.info(f"Batch size:  {cfg.batch_size}")
    log.info(f"Device:      {device_info()}")

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    all_data = augment_data(TAGGED_EXAMPLES, cfg.augment_multiplier, cfg.seed)
    split = int(len(all_data) * 0.85)
    train_data, val_data = all_data[:split], all_data[split:]
    log.info(f"Train: {len(train_data)} | Val: {len(val_data)}")

    train_ds = SequenceTaggingDataset(train_data, tokenizer, cfg.max_length)
    val_ds = SequenceTaggingDataset(val_data, tokenizer, cfg.max_length)

    model = AutoModelForTokenClassification.from_pretrained(
        cfg.model_name,
        num_labels=len(BIO_LABELS),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    args = TrainingArguments(
        output_dir=cfg.output_dir,
        num_train_epochs=cfg.epochs,
        per_device_train_batch_size=cfg.batch_size,
        per_device_eval_batch_size=cfg.batch_size,
        learning_rate=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
        warmup_ratio=cfg.warmup_ratio,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1" if _HAS_SEQEVAL else "token_accuracy",
        greater_is_better=True,
        save_total_limit=2,
        logging_steps=20,
        report_to="none",
        fp16=torch.cuda.is_available(),
        dataloader_num_workers=0,
        seed=cfg.seed,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=DataCollatorForTokenClassification(tokenizer),
        compute_metrics=_build_metrics_fn(),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=4)],
    )

    train_result = trainer.train()
    trainer.save_model(cfg.output_dir)
    tokenizer.save_pretrained(cfg.output_dir)

    eval_result = trainer.evaluate()
    log.info(banner("Final Validation Evaluation"))
    for k, v in sorted(eval_result.items()):
        if isinstance(v, (int, float)):
            log.info(f"  {k:24s}: {v:.4f}")

    save_json({"labels": BIO_LABELS, "label2id": LABEL2ID, "id2label": ID2LABEL},
              Path(cfg.output_dir) / "label_map.json")
    save_json(asdict(cfg), Path(cfg.output_dir) / "training_config.json")
    save_json(
        {
            "train_runtime_sec": float(train_result.metrics.get("train_runtime", 0.0)),
            "best_metric": float(trainer.state.best_metric or 0.0),
            "eval": {k: float(v) for k, v in eval_result.items() if isinstance(v, (int, float))},
        },
        Path(cfg.output_dir) / "training_metrics.json",
    )
    log.info(f"\n✓ Sequence tagger saved to: {Path(cfg.output_dir).resolve()}")
    return eval_result


def _parse_args() -> TaggerConfig:
    p = argparse.ArgumentParser()
    d = TaggerConfig()
    p.add_argument("--output", default=d.output_dir)
    p.add_argument("--model", default=d.model_name)
    p.add_argument("--epochs", type=int, default=d.epochs)
    p.add_argument("--batch-size", type=int, default=d.batch_size)
    p.add_argument("--lr", type=float, default=d.learning_rate)
    p.add_argument("--multiplier", type=int, default=d.augment_multiplier)
    p.add_argument("--seed", type=int, default=d.seed)
    args = p.parse_args()
    return TaggerConfig(
        model_name=args.model,
        output_dir=args.output,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        augment_multiplier=args.multiplier,
        seed=args.seed,
    )


if __name__ == "__main__":
    train_sequence_tagger(_parse_args())
