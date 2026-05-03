"""
End-to-end ML pipeline orchestrator for the Figure-of-Speech Detector.

Runs, in order:
    1. generate_dataset       (synthetic + augmented data)
    2. train_classifier       (multi-label DistilBERT/RoBERTa/DeBERTa)
    3. train_sequence_tagger  (BIO span tagger)
    4. evaluate               (test-set metrics + report)

Usage:
    python run_pipeline.py                 # full pipeline, defaults
    python run_pipeline.py --skip-data     # reuse existing dataset
    python run_pipeline.py --skip-tagger   # skip sequence tagger
    python run_pipeline.py --quick         # tiny config for smoke testing
"""

from __future__ import annotations

import argparse
import time

from config import DataConfig, TaggerConfig, TrainConfig
from utils import banner, get_logger

log = get_logger("pipeline")


def _quick(cfg: DataConfig, tcfg: TrainConfig, scfg: TaggerConfig) -> None:
    cfg.samples_per_class = 80
    cfg.augment_factor = 2
    tcfg.epochs = 2
    tcfg.batch_size = 8
    tcfg.fp16 = False
    scfg.epochs = 3
    scfg.augment_multiplier = 8


def main() -> None:
    p = argparse.ArgumentParser(description="Run the full ML training pipeline.")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--skip-data", action="store_true")
    p.add_argument("--skip-classifier", action="store_true")
    p.add_argument("--skip-tagger", action="store_true")
    p.add_argument("--skip-eval", action="store_true")
    p.add_argument("--quick", action="store_true", help="Tiny config for smoke tests.")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    data_cfg = DataConfig(data_dir=args.data_dir, seed=args.seed)
    train_cfg = TrainConfig(seed=args.seed)
    tag_cfg = TaggerConfig(seed=args.seed)
    if args.quick:
        _quick(data_cfg, train_cfg, tag_cfg)
        log.info("Running in QUICK mode (smoke test).")

    t0 = time.time()
    log.info(banner("STEP 1 — Dataset generation"))
    if not args.skip_data:
        from generate_dataset import generate_dataset, write_dataset
        splits = generate_dataset(data_cfg)
        write_dataset(splits, data_cfg.data_dir)
    else:
        log.info("Skipped (--skip-data).")

    log.info(banner("STEP 2 — Classifier training"))
    if not args.skip_classifier:
        from train_classifier import train as train_cls
        train_cls(train_cfg, data_dir=data_cfg.data_dir)
    else:
        log.info("Skipped (--skip-classifier).")

    log.info(banner("STEP 3 — Sequence tagger training"))
    if not args.skip_tagger:
        from train_sequence_tagger import train_sequence_tagger
        train_sequence_tagger(tag_cfg)
    else:
        log.info("Skipped (--skip-tagger).")

    log.info(banner("STEP 4 — Evaluation on test set"))
    if not args.skip_eval and not args.skip_classifier:
        from evaluate import evaluate
        evaluate(model_path=train_cfg.output_dir, data_dir=data_cfg.data_dir)
    else:
        log.info("Skipped (--skip-eval).")

    log.info(banner(f"Pipeline complete in {time.time() - t0:.1f}s ✓"))


if __name__ == "__main__":
    main()
