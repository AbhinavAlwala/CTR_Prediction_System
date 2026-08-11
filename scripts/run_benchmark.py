#!/usr/bin/env python3
"""
run_benchmark.py — Trains LR + LightGBM on synthetic CTR data and produces
a full benchmark results file: results/benchmark_results.json + .md
"""
import sys
import json
import time
import logging
import yaml
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from training.trainer import Trainer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("benchmark")

RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)


def load_or_generate_data(config: dict) -> pd.DataFrame:
    """Use pre-generated synthetic dataset or create fresh one."""
    path = ROOT / "data" / "processed" / "sample_ctr_data.parquet"
    if path.exists():
        logger.info(f"Loading existing dataset: {path}")
        return pd.read_parquet(path)

    logger.info("Generating synthetic CTR dataset (5000 rows)…")
    np.random.seed(42)
    n = 5000
    df = pd.DataFrame({
        "user_id":                  np.random.randint(1000, 9999, n).astype(str),
        "ad_id":                    np.random.randint(100, 999, n).astype(str),
        "campaign_id":              np.random.randint(10, 99, n).astype(str),
        "advertiser_id":            np.random.randint(1, 50, n).astype(str),
        "site_id":                  np.random.choice(["site_a", "site_b", "site_c"], n),
        "device_type":              np.random.choice(["mobile", "desktop", "tablet"], n),
        "browser":                  np.random.choice(["chrome", "safari", "firefox"], n),
        "os":                       np.random.choice(["ios", "android", "windows", "macos"], n),
        "geo_location":             np.random.choice(["US", "UK", "CA", "IN", "DE"], n),
        "hour_of_day":              np.random.randint(0, 24, n),
        "day_of_week":              np.random.randint(0, 7, n),
        "user_age":                 np.random.randint(18, 65, n).astype(float),
        "ad_size_width":            np.random.choice([300, 728, 160], n).astype(float),
        "ad_size_height":           np.random.choice([250, 90, 600], n).astype(float),
        "session_duration_sec":     np.random.uniform(5, 600, n),
        "pages_viewed":             np.random.randint(1, 20, n).astype(float),
        "user_historical_ctr":      np.random.uniform(0.01, 0.25, n),
        "ad_bid_price":             np.random.uniform(0.1, 5.0, n),
        "time_since_last_click_hrs": np.random.uniform(0.1, 72.0, n),
        "click":                    np.random.choice([0, 1], n, p=[0.85, 0.15]),
    })
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path)
    return df


def run_model(trainer: Trainer, df: pd.DataFrame, model_type: str) -> dict:
    """Train a single model and return timing + metrics."""
    logger.info(f"▶ Training {model_type.upper()}…")
    t0 = time.perf_counter()
    result = trainer.train(df, model_type=model_type, run_name=f"benchmark_{model_type}")
    elapsed = time.perf_counter() - t0
    result["train_time_sec"] = round(elapsed, 2)
    result["model_type"] = model_type
    return result


def format_metric(val) -> str:
    if val is None:
        return "N/A"
    return f"{val:.4f}"


def build_markdown_table(benchmark: list) -> str:
    cols = ["Model", "AUC", "LogLoss", "Gini", "KS Stat", "Precision", "Recall", "F1", "Train Time"]

    header = "| " + " | ".join(cols) + " |"
    sep    = "| " + " | ".join(["---"] * len(cols)) + " |"

    rows = []
    for r in benchmark:
        m = r["test_metrics"]
        rows.append(
            f"| **{r['model_type'].upper()}** "
            f"| {format_metric(m.get('auc'))} "
            f"| {format_metric(m.get('logloss'))} "
            f"| {format_metric(m.get('gini'))} "
            f"| {format_metric(m.get('ks_statistic'))} "
            f"| {format_metric(m.get('precision'))} "
            f"| {format_metric(m.get('recall'))} "
            f"| {format_metric(m.get('f1'))} "
            f"| {r['train_time_sec']}s |"
        )

    return "\n".join([header, sep] + rows)


def main():
    config_path = ROOT / "config" / "config.yaml"
    with open(config_path) as f:
        config = yaml.safe_load(f)

    # Use local file-based tracking; shrink hashing for speed
    config["training"]["experiment_tracking"]["backend"] = "none"
    config["features"]["hashing"]["num_buckets"] = 1000

    df = load_or_generate_data(config)
    logger.info(f"Dataset: {len(df)} rows | CTR={df['click'].mean():.3%}")

    trainer = Trainer(config)

    models_to_benchmark = ["lr", "lightgbm"]
    benchmark_results = []

    for model_type in models_to_benchmark:
        try:
            result = run_model(trainer, df, model_type)
            benchmark_results.append(result)
            metrics = result["test_metrics"]
            logger.info(
                f"  ✓ {model_type.upper()} | "
                f"AUC={format_metric(metrics.get('auc'))} | "
                f"LogLoss={format_metric(metrics.get('logloss'))} | "
                f"Gini={format_metric(metrics.get('gini'))} | "
                f"Time={result['train_time_sec']}s"
            )
        except Exception as e:
            logger.error(f"  ✗ {model_type} failed: {e}")

    # --- Save JSON ---
    json_path = RESULTS_DIR / "benchmark_results.json"
    with open(json_path, "w") as f:
        json.dump(benchmark_results, f, indent=2, default=str)
    logger.info(f"Saved JSON results → {json_path}")

    # --- Save Markdown ---
    md_path = RESULTS_DIR / "benchmark_results.md"
    ts = datetime.now().strftime("%Y-%m-%d %H:%M")
    md = f"""# AdRank CTR Prediction - Benchmark Results

Generated: {ts} | Dataset: {len(df)} synthetic rows | CTR~{df['click'].mean():.1%}

## Model Comparison

{build_markdown_table(benchmark_results)}

> Models trained on synthetic dataset with 1 000-bucket feature hashing.
> Production results use 50M+ impressions with 1M-bucket hashing (see README).

## Metrics Explained

| Metric | What it Measures |
|--------|-----------------|
| **AUC** | Ranking quality (area under ROC curve) |
| **LogLoss** | Calibrated probability quality |
| **Gini** | 2xAUC - 1; normalized discrimination power |
| **KS Stat** | Max class separation (Kolmogorov-Smirnov) |
| **Precision** | Fraction of predicted clicks that were real |
| **Recall** | Fraction of real clicks correctly predicted |
| **F1** | Harmonic mean of Precision & Recall |

## Optimal Thresholds

"""
    for r in benchmark_results:
        thr = r.get("optimal_threshold", 0.5)
        thr_m = r.get("threshold_metrics", {})
        md += (
            f"### {r['model_type'].upper()}\n"
            f"- Optimal threshold (Youden-J): **{thr:.4f}**\n"
            f"- Precision @ threshold: {format_metric(thr_m.get('precision'))}\n"
            f"- Recall @ threshold: {format_metric(thr_m.get('recall'))}\n"
            f"- F1 @ threshold: {format_metric(thr_m.get('f1'))}\n\n"
        )

    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md)
    logger.info(f"Saved Markdown results → {md_path}")

    logger.info("=" * 60)
    logger.info("BENCHMARK COMPLETE")
    for r in benchmark_results:
        m = r["test_metrics"]
        logger.info(
            f"  {r['model_type'].upper():12s} | AUC={format_metric(m.get('auc'))} | "
            f"LogLoss={format_metric(m.get('logloss'))} | Gini={format_metric(m.get('gini'))}"
        )


if __name__ == "__main__":
    main()
