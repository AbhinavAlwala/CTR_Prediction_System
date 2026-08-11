#!/usr/bin/env python3
import argparse
import logging
import yaml
from pathlib import Path

import pandas as pd
from training.trainer import Trainer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="CTR Model Training")
    parser.add_argument("--config", default="config/config.yaml", help="Path to config")
    parser.add_argument("--data", required=True, help="Path to training data (parquet)")
    parser.add_argument("--model", default="lr", choices=["lr", "xgboost", "lightgbm", "deepfm", "wide_deep"])
    parser.add_argument("--run-name", default=None, help="Experiment run name")
    parser.add_argument("--cv", action="store_true", help="Run cross-validation")
    parser.add_argument("--cv-folds", type=int, default=5)

    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    logger.info(f"Loading data from {args.data}")
    df = pd.read_parquet(args.data)
    logger.info(f"Loaded {len(df)} records (CTR: {df['click'].mean():.4f})")

    trainer = Trainer(config)

    if args.cv:
        result = trainer.cross_validate(df, args.model, args.cv_folds)
        metrics = result["average_metrics"]
        logger.info(f"CV Results: AUC = {metrics.get('mean_auc', 'N/A'):.4f} +/- {metrics.get('std_auc', 'N/A'):.4f}")
    else:
        result = trainer.train(df, args.model, args.run_name)
        metrics = result["test_metrics"]
        logger.info(f"Test Results: AUC = {metrics.get('auc', 'N/A'):.4f}, LogLoss = {metrics.get('logloss', 'N/A'):.4f}")

    with open("run_result.yaml", "w") as f:
        yaml.dump(result, f)

    logger.info("Experiment complete")


if __name__ == "__main__":
    main()
