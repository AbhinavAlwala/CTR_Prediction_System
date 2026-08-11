#!/usr/bin/env python3
import argparse
import logging
import yaml
import subprocess
import sys
from pathlib import Path
from datetime import datetime

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def run_stage(name: str, cmd: list) -> bool:
    logger.info(f"=== Stage: {name} ===")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        logger.error(f"Stage '{name}' FAILED:\n{result.stderr}")
        return False
    logger.info(f"Stage '{name}' passed")
    return True


def main():
    parser = argparse.ArgumentParser(description="CTR Training Pipeline")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--data", required=True)
    parser.add_argument("--models", nargs="+", default=["lr", "xgboost", "lightgbm"])
    parser.add_argument("--skip-validation", action="store_true")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    logger.info(f"Pipeline run: {run_id}")

    if not args.skip_validation:
        if not run_stage("Data Validation", [
            sys.executable, "scripts/validate_data.py", "--data", args.data
        ]):
            sys.exit(1)

    for model_type in args.models:
        logger.info(f"Training model: {model_type}")
        if not run_stage(f"Train {model_type}", [
            sys.executable, "scripts/run_experiment.py",
            "--config", args.config,
            "--data", args.data,
            "--model", model_type,
            "--run-name", f"{run_id}_{model_type}",
        ]):
            logger.warning(f"Model {model_type} failed, continuing...")

    run_stage("Model Comparison", [
        sys.executable, "scripts/model_comparison.py",
        "--config", args.config,
    ])

    logger.info(f"Pipeline {run_id} complete")


if __name__ == "__main__":
    main()
