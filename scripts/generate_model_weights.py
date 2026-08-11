#!/usr/bin/env python3
import os
import sys
import yaml
import logging
from pathlib import Path
import numpy as np
import pandas as pd

# Add root directory to sys.path
root_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root_dir))

from training.trainer import Trainer

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("generate_model_weights")

def generate_synthetic_data(n_samples: int = 1000) -> pd.DataFrame:
    np.random.seed(42)
    data = {
        # Categoricals
        "user_id": np.random.randint(1000, 9999, size=n_samples).astype(str),
        "ad_id": np.random.randint(100, 999, size=n_samples).astype(str),
        "campaign_id": np.random.randint(10, 99, size=n_samples).astype(str),
        "advertiser_id": np.random.randint(1, 50, size=n_samples).astype(str),
        "site_id": np.random.choice(["site_a", "site_b", "site_c"], size=n_samples),
        "device_type": np.random.choice(["mobile", "desktop", "tablet"], size=n_samples),
        "browser": np.random.choice(["chrome", "safari", "firefox"], size=n_samples),
        "os": np.random.choice(["ios", "android", "windows", "macos"], size=n_samples),
        "geo_location": np.random.choice(["US", "UK", "CA", "IN", "DE"], size=n_samples),
        "hour_of_day": np.random.randint(0, 24, size=n_samples),
        "day_of_week": np.random.randint(0, 7, size=n_samples),

        # Numericals
        "user_age": np.random.randint(18, 65, size=n_samples).astype(float),
        "ad_size_width": np.random.choice([300, 728, 160], size=n_samples).astype(float),
        "ad_size_height": np.random.choice([250, 90, 600], size=n_samples).astype(float),
        "session_duration_sec": np.random.uniform(5, 600, size=n_samples),
        "pages_viewed": np.random.randint(1, 20, size=n_samples).astype(float),
        "user_historical_ctr": np.random.uniform(0.01, 0.25, size=n_samples),
        "ad_bid_price": np.random.uniform(0.1, 5.0, size=n_samples),
        "time_since_last_click_hrs": np.random.uniform(0.1, 72.0, size=n_samples),

        # Target Label
        "click": np.random.choice([0, 1], size=n_samples, p=[0.85, 0.15]),
    }
    return pd.DataFrame(data)

def main():
    config_path = root_dir / "config" / "config.yaml"
    with open(config_path) as f:
        config = yaml.safe_load(f)

    # Use local tracking & compact hashing for fast local training
    config["training"]["experiment_tracking"]["backend"] = "none"
    config["features"]["hashing"]["num_buckets"] = 1000

    logger.info("Generating synthetic dataset for CTR model training...")
    df = generate_synthetic_data(n_samples=1000)

    data_dir = root_dir / "data" / "processed"
    data_dir.mkdir(parents=True, exist_ok=True)
    dataset_path = data_dir / "sample_ctr_data.parquet"
    df.to_parquet(dataset_path)
    logger.info(f"Saved dataset to {dataset_path}")

    logger.info("Initiating model training for 'lr' (Logistic Regression baseline)...")
    trainer = Trainer(config)
    result = trainer.train(df, model_type="lr", run_name="local_weights_gen")

    # Save a canonical weights copy to models/saved/
    saved_models_dir = root_dir / "models" / "saved"
    saved_models_dir.mkdir(parents=True, exist_ok=True)
    canonical_weights_path = saved_models_dir / "model.pkl"
    
    # Reload model from trainer run directory and save canonical copy
    from models.lr.logistic_regression import LRModel
    lr_model = LRModel(config)
    lr_model.build()
    
    # Combined features matrix transformation to train weights directly
    features = trainer.feature_pipeline.transform(df.drop(columns=["click"]))
    combined = np.hstack([features["hashed_features"], features["numerical"]])
    lr_model.train(combined, df["click"].to_numpy())
    lr_model.save(str(canonical_weights_path))

    logger.info(f"SUCCESS: Model weights successfully created and saved to: {canonical_weights_path}")

if __name__ == "__main__":
    main()
