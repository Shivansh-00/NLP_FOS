# 🧠 ML Training Pipeline — Figure of Speech Detector

Production-grade training pipeline for the multi-label figure-of-speech
classifier and BIO span tagger that power the backend NLP service.

## What's inside

| File | Purpose |
|---|---|
| [config.py](config.py) | Type-safe dataclasses for `DataConfig`, `TrainConfig`, `TaggerConfig`. |
| [utils.py](utils.py) | Seeding, device selection, structured logging, JSON I/O. |
| [losses.py](losses.py) | `FocalLoss`, `AsymmetricLoss` (ASL — SOTA for multi-label). |
| [augmentation.py](augmentation.py) | EDA-style text augmentation (synonym, swap, deletion, opener/closer). |
| [generate_dataset.py](generate_dataset.py) | Templates + slot-filling + augmentation → stratified train/val/test. |
| [preprocess_dataset.py](preprocess_dataset.py) | Datasets, class weights, weighted samplers, JSONL/CSV/JSON loaders. |
| [train_classifier.py](train_classifier.py) | Pluggable-loss multi-label fine-tuning + per-class threshold tuning. |
| [train_sequence_tagger.py](train_sequence_tagger.py) | BIO token classification with `seqeval` entity-level F1. |
| [evaluate.py](evaluate.py) | Per-class P/R/F1, ROC/PR AUC, confusion matrix, error analysis, Markdown report. |
| [run_pipeline.py](run_pipeline.py) | End-to-end orchestrator (data → classifier → tagger → eval). |

## Headline upgrades

1. **State-of-the-art loss**: Asymmetric Loss (Ridnik et al., 2021) by default — significantly outperforms BCE on imbalanced multi-label data.
2. **Class-aware training**: per-label `pos_weight`, focal `alpha`, and weighted random sampler.
3. **Per-class threshold tuning** on the validation set after training, persisted to `thresholds.json` and consumed by `evaluate.py` and the backend.
4. **Stratified splits** that guarantee every class appears in train / val / test.
5. **Combinatorial slot-filling templates** + EDA augmentation produce thousands of varied samples without external dependencies.
6. **Realistic multi-label co-occurrences** (e.g. simile + personification).
7. **Rich artifacts** saved alongside the model: `label_map.json`, `thresholds.json`, `training_config.json`, `training_metrics.json`, `TRAINING_REPORT.md`, `EVALUATION_REPORT.md`.
8. **`seqeval` entity-level metrics** for the sequence tagger.
9. **Deterministic** — single seed controls Python / NumPy / PyTorch / cuDNN.
10. **FP16 / BF16** auto-detection on CUDA, with cosine LR schedule + warmup.

## Quick start

```bash
cd ml_training
pip install -r requirements.txt

# Smoke test (≈ 1-2 minutes on CPU)
python run_pipeline.py --quick

# Full pipeline (recommended)
python run_pipeline.py
```

## Step-by-step usage

```bash
# 1. Generate the dataset
python generate_dataset.py --samples-per-class 500 --augment-factor 6

# 2. Train classifier with Asymmetric Loss
python train_classifier.py --loss asl --epochs 12 --lr 2e-5

# 3. Train BIO span tagger
python train_sequence_tagger.py --epochs 20

# 4. Evaluate on the held-out test set
python evaluate.py

# 5. Try a single-text prediction
python evaluate.py --predict "Her smile was as bright as the morning sun."
```

## Switching base model

Any HuggingFace encoder works. Try a stronger backbone for an extra F1 boost:

```bash
python train_classifier.py --model roberta-base
python train_classifier.py --model microsoft/deberta-v3-base
```

## Output layout

After a full run you'll find:

```
ml_training/data/
    train.csv  val.csv  test.csv
    train.jsonl  val.jsonl  test.jsonl
    dataset.json  manifest.json
    evaluation_results.json
    EVALUATION_REPORT.md

backend/saved_models/classifier/
    config.json  pytorch_model.bin  tokenizer files…
    label_map.json
    thresholds.json
    training_config.json
    training_metrics.json
    threshold_search.json
    TRAINING_REPORT.md

backend/saved_models/sequence_tagger/
    config.json  pytorch_model.bin  tokenizer files…
    label_map.json
    training_config.json
    training_metrics.json
```

The backend automatically loads `thresholds.json` and `label_map.json` when present.
