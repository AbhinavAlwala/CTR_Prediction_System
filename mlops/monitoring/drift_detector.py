import logging
from typing import Dict, List, Optional, Tuple
from collections import deque
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, wasserstein_distance

logger = logging.getLogger(__name__)


class DriftDetector:
    def __init__(self, config: dict):
        monitor_config = config["monitoring"]
        self.method = monitor_config["drift_detection"]["method"]
        self.psi_threshold = monitor_config["drift_detection"]["psi_threshold"]
        self.window_size = monitor_config["drift_detection"]["window_size"]
        self.reference_distributions: Dict[str, np.ndarray] = {}
        self.recent_predictions: deque = deque(maxlen=self.window_size)

    def set_reference(self, feature_name: str, distribution: np.ndarray):
        self.reference_distributions[feature_name] = distribution

    def compute_psi(self, expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
        # Use the union of both distributions to define bin edges
        combined_min = min(expected.min(), actual.min())
        combined_max = max(expected.max(), actual.max())
        bin_edges = np.linspace(combined_min, combined_max, bins + 1)

        expected_hist, _ = np.histogram(expected, bins=bin_edges)
        actual_hist, _ = np.histogram(actual, bins=bin_edges)

        # Smooth to avoid log(0)
        expected_hist = np.clip(expected_hist.astype(float), 1e-10, None)
        actual_hist = np.clip(actual_hist.astype(float), 1e-10, None)

        expected_pct = expected_hist / expected_hist.sum()
        actual_pct = actual_hist / actual_hist.sum()

        psi = float(np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct)))
        return psi

    def detect_drift(
        self,
        features: pd.DataFrame,
        predictions: np.ndarray,
    ) -> Dict[str, dict]:
        drift_results = {}
        for col in features.columns:
            if col not in self.reference_distributions:
                continue

            ref = self.reference_distributions[col]
            curr = features[col].values

            if self.method == "psi":
                score = self.compute_psi(ref, curr)
            elif self.method == "ks_test":
                stat, p_value = ks_2samp(ref, curr)
                score = stat
            elif self.method == "wasserstein":
                score = float(wasserstein_distance(ref, curr))
            else:
                raise ValueError(f"Unknown drift method: {self.method}")

            drift_detected = score > self.psi_threshold
            drift_results[col] = {
                "score": score,
                "drift_detected": drift_detected,
                "method": self.method,
                "timestamp": datetime.now().isoformat(),
            }

            if drift_detected:
                logger.warning(
                    f"Drift detected in '{col}': {self.method}={score:.4f} "
                    f"(threshold={self.psi_threshold})"
                )

        return drift_results


class PerformanceMonitor:
    def __init__(self, config: dict):
        monitor_config = config["monitoring"]
        self.eval_freq_hours = monitor_config["performance"]["evaluation_frequency_hours"]
        self.alert_threshold_auc_drop = monitor_config["performance"]["alert_threshold_auc_drop"]
        self.metrics_history: List[dict] = []

    def evaluate_slice(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_proba: np.ndarray,
        slice_name: str = "overall",
    ) -> dict:
        from sklearn.metrics import roc_auc_score, log_loss, precision_score, recall_score, f1_score

        metrics = {
            "slice": slice_name,
            "timestamp": datetime.now().isoformat(),
            "auc": roc_auc_score(y_true, y_proba) if len(np.unique(y_true)) > 1 else 0.0,
            "logloss": log_loss(y_true, y_proba),
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred, zero_division=0),
            "f1": f1_score(y_true, y_pred, zero_division=0),
            "ctr": float(y_true.mean()),
            "count": len(y_true),
        }

        self.metrics_history.append(metrics)
        self._check_degradation(metrics)
        return metrics

    def _check_degradation(self, current: dict):
        if len(self.metrics_history) < 2:
            return
        prev = self.metrics_history[-2]
        auc_drop = prev.get("auc", 0) - current.get("auc", 0)
        if auc_drop > self.alert_threshold_auc_drop:
            logger.error(
                f"Performance degradation: AUC dropped by {auc_drop:.4f}. "
                f"Previous: {prev['auc']:.4f}, Current: {current['auc']:.4f}"
            )

    def get_latest_metrics(self) -> Optional[dict]:
        return self.metrics_history[-1] if self.metrics_history else None


class PredictionLogger:
    def __init__(self, config: dict):
        self.config = config["monitoring"]["logging"]

    def log_prediction(
        self,
        features: dict,
        prediction: float,
        probability: float,
        model_version: str,
        ground_truth: Optional[float] = None,
    ):
        record = {
            "timestamp": datetime.now().isoformat(),
            "features": features,
            "prediction": prediction,
            "probability": probability,
            "model_version": model_version,
            "ground_truth": ground_truth,
        }
        self._write(record)

    def _write(self, record: dict):
        from pyspark.sql import SparkSession
        spark = SparkSession.builder.getOrCreate()
        df = spark.createDataFrame([record])
        df.write.mode("append").saveAsTable(
            self.config["predictions_table"]
        )

    def log_metrics(self, metrics: dict):
        from pyspark.sql import SparkSession
        spark = SparkSession.builder.getOrCreate()
        df = spark.createDataFrame([metrics])
        df.write.mode("append").saveAsTable(
            self.config["metrics_table"]
        )
