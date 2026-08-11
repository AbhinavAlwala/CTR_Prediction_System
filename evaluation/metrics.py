import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_auc_score,
    log_loss,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    precision_recall_curve,
    average_precision_score,
    brier_score_loss,
    roc_curve,
)

logger = logging.getLogger(__name__)


class CTRMetrics:
    def __init__(self, config: dict):
        self.config = config
        self.metrics_to_compute = config["evaluation"]["metrics"]

    def compute_all(
        self, y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray
    ) -> Dict[str, float]:
        results = {}
        for metric in self.metrics_to_compute:
            try:
                value = self._compute_single(metric, y_true, y_pred, y_proba)
                results[metric] = value
            except Exception as e:
                logger.warning(f"Failed to compute metric '{metric}': {e}")
                results[metric] = None
        return results

    def _compute_single(
        self, metric: str, y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray
    ) -> float:
        if metric == "auc":
            return float(roc_auc_score(y_true, y_proba))
        elif metric == "logloss":
            return float(log_loss(y_true, y_proba))
        elif metric == "accuracy":
            return float(accuracy_score(y_true, y_pred))
        elif metric == "precision":
            return float(precision_score(y_true, y_pred, zero_division=0))
        elif metric == "recall":
            return float(recall_score(y_true, y_pred, zero_division=0))
        elif metric == "f1":
            return float(f1_score(y_true, y_pred, zero_division=0))
        elif metric == "gini":
            auc = roc_auc_score(y_true, y_proba)
            return float(2 * auc - 1)
        elif metric == "ks_statistic":
            fpr, tpr, _ = roc_curve(y_true, y_proba)
            return float(np.max(tpr - fpr))
        elif metric == "calibration_error":
            return float(self._expected_calibration_error(y_true, y_proba))
        elif metric == "average_precision":
            return float(average_precision_score(y_true, y_proba))
        elif metric == "brier_score":
            return float(brier_score_loss(y_true, y_proba))
        else:
            raise ValueError(f"Unknown metric: {metric}")

    def _expected_calibration_error(
        self, y_true: np.ndarray, y_proba: np.ndarray, n_bins: int = 10
    ) -> float:
        bin_boundaries = np.linspace(0, 1, n_bins + 1)
        bin_indices = np.digitize(y_proba, bin_boundaries) - 1
        bin_indices = np.clip(bin_indices, 0, n_bins - 1)

        ece = 0.0
        for i in range(n_bins):
            mask = bin_indices == i
            if np.any(mask):
                bin_acc = np.mean(y_true[mask])
                bin_conf = np.mean(y_proba[mask])
                ece += np.abs(bin_acc - bin_conf) * np.sum(mask) / len(y_true)
        return float(ece)

    @staticmethod
    def find_optimal_threshold(
        y_true: np.ndarray,
        y_proba: np.ndarray,
        method: str = "youden_j",
        cost_matrix: Optional[Dict[str, float]] = None,
    ) -> Tuple[float, Dict[str, float]]:
        precisions, recalls, thresholds = precision_recall_curve(y_true, y_proba)
        fpr, tpr, roc_thresholds = roc_curve(y_true, y_proba)

        if method == "youden_j":
            youden_j = tpr - fpr
            best_idx = np.argmax(youden_j)
            best_threshold = roc_thresholds[best_idx]
        elif method == "maximized_f1":
            f1_scores = 2 * (precisions[:-1] * recalls[:-1]) / (
                precisions[:-1] + recalls[:-1] + 1e-10
            )
            best_idx = np.argmax(f1_scores)
            best_threshold = thresholds[best_idx]
        elif method == "cost_based":
            fp_cost = cost_matrix.get("fp_cost", 1.0) if cost_matrix else 1.0
            fn_cost = cost_matrix.get("fn_cost", 5.0) if cost_matrix else 5.0
            total_cost = (
                fpr * fp_cost * (1 - y_true.mean())
                + (1 - tpr) * fn_cost * y_true.mean()
            )
            best_idx = np.argmin(total_cost)
            best_threshold = roc_thresholds[best_idx]
        else:
            best_threshold = 0.5

        y_pred_opt = (y_proba >= best_threshold).astype(int)
        opt_metrics = {
            "precision": precision_score(y_true, y_pred_opt, zero_division=0),
            "recall": recall_score(y_true, y_pred_opt, zero_division=0),
            "f1": f1_score(y_true, y_pred_opt, zero_division=0),
            "threshold": best_threshold,
        }
        return best_threshold, opt_metrics


class ModelCalibrator:
    def __init__(self, method: str = "isotonic"):
        self.method = method
        self.calibrator = None

    def fit(self, y_true: np.ndarray, y_proba: np.ndarray):
        if self.method == "isotonic":
            from sklearn.isotonic import IsotonicRegression
            self.calibrator = IsotonicRegression(out_of_bounds="clip")
            self.calibrator.fit(y_proba, y_true)
        elif self.method == "platts":
            from sklearn.linear_model import LogisticRegression
            self.calibrator = LogisticRegression(C=1.0, class_weight="balanced")
            y_proba_2d = y_proba.reshape(-1, 1)
            self.calibrator.fit(y_proba_2d, y_true)
        else:
            raise ValueError(f"Unknown calibration method: {self.method}")

    def calibrate(self, y_proba: np.ndarray) -> np.ndarray:
        if self.calibrator is None:
            raise RuntimeError("Calibrator not fitted. Call fit() first.")
        if self.method == "isotonic":
            return self.calibrator.predict(y_proba)
        else:
            return self.calibrator.predict_proba(y_proba.reshape(-1, 1))[:, 1]
