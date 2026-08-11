import logging
import os
import json
from datetime import datetime
from typing import Dict, Optional, Tuple
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold

from models.model_factory import ModelFactory
from features.feature_engineering import FeaturePipeline
from evaluation.metrics import CTRMetrics, ModelCalibrator

logger = logging.getLogger(__name__)


class FocalLoss:
    def __init__(self, gamma: float = 2.0, alpha: float = 0.25):
        self.gamma = gamma
        self.alpha = alpha

    def __call__(self, y_pred: np.ndarray, y_true: np.ndarray) -> float:
        epsilon = 1e-7
        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
        pt = np.where(y_true == 1, y_pred, 1 - y_pred)
        alpha_t = np.where(y_true == 1, self.alpha, 1 - self.alpha)
        loss = -alpha_t * (1 - pt) ** self.gamma * np.log(pt)
        return float(np.mean(loss))


class ImbalanceHandler:
    def __init__(self, config: dict):
        self.config = config["training"]["class_imbalance"]
        self.method = self.config.get("method", "focal_loss")

    def get_sample_weights(self, y: np.ndarray) -> np.ndarray:
        if self.method == "weighted_sampling":
            pos_weight = len(y) / (2 * y.sum())
            neg_weight = len(y) / (2 * (len(y) - y.sum()))
            return np.where(y == 1, pos_weight, neg_weight)
        return np.ones_like(y, dtype=np.float32)

    def resample(self, X: pd.DataFrame, y: pd.Series) -> Tuple[pd.DataFrame, pd.Series]:
        if self.method == "oversampling":
            from imblearn.over_sampling import SMOTE
            smote = SMOTE(random_state=42)
            X_res, y_res = smote.fit_resample(X, y)
            return X_res, y_res
        elif self.method == "undersampling":
            from imblearn.under_sampling import RandomUnderSampler
            rus = RandomUnderSampler(random_state=42)
            X_res, y_res = rus.fit_resample(X, y)
            return X_res, y_res
        return X, y

    def get_loss(self):
        if self.method == "focal_loss":
            return FocalLoss(
                gamma=self.config.get("focal_loss_gamma", 2.0),
                alpha=self.config.get("focal_loss_alpha", 0.25),
            )
        return None


class ExperimentTracker:
    def __init__(self, config: dict):
        self.config = config["training"]["experiment_tracking"]
        self.backend = self.config.get("backend", "mlflow")
        self.experiment_name = self.config.get("experiment_name", "ctr_prediction")
        self._init_backend()

    def _init_backend(self):
        if self.backend == "mlflow":
            import mlflow
            mlflow.set_tracking_uri(
                self.config.get("tracking_uri", "http://mlflow-server:5000")
            )
            mlflow.set_experiment(self.experiment_name)

    def log_params(self, params: dict):
        if self.backend == "mlflow":
            import mlflow
            mlflow.log_params(params)

    def log_metrics(self, metrics: dict, step: Optional[int] = None):
        if self.backend == "mlflow":
            import mlflow
            mlflow.log_metrics(metrics, step=step)

    def log_artifact(self, local_path: str):
        if self.backend == "mlflow":
            import mlflow
            mlflow.log_artifact(local_path)

    def log_model(self, model, artifact_path: str):
        if self.backend == "mlflow":
            import mlflow
            mlflow.sklearn.log_model(model, artifact_path)

    def start_run(self, run_name: Optional[str] = None):
        if self.backend == "mlflow":
            import mlflow
            return mlflow.start_run(run_name=run_name)
        return None

    def end_run(self):
        if self.backend == "mlflow":
            import mlflow
            mlflow.end_run()


class Trainer:
    def __init__(self, config: dict):
        self.config = config
        self.feature_pipeline = FeaturePipeline(config)
        self.metrics_calculator = CTRMetrics(config)
        self.imbalance_handler = ImbalanceHandler(config)
        self.tracker = ExperimentTracker(config)
        self.calibrator = ModelCalibrator(
            method=config["evaluation"]["calibration"]["method"]
        )

    def train(
        self,
        df: pd.DataFrame,
        model_type: str = "lr",
        run_name: Optional[str] = None,
    ) -> Dict:
        train_config = self.config["training"]
        random_state = train_config.get("random_state", 42)
        test_size = train_config.get("test_size", 0.2)

        y = df[self.config["data"]["schema"]["label"]].to_numpy()
        X = df.drop(columns=[self.config["data"]["schema"]["label"]])

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )

        X_train, X_val, y_train, y_val = train_test_split(
            X_train, y_train,
            test_size=train_config.get("val_size", 0.1) / (1 - test_size),
            random_state=random_state,
            stratify=y_train,
        )

        if self.imbalance_handler.method in ("oversampling", "undersampling"):
            X_train_res, y_train_res = self.imbalance_handler.resample(
                X_train.reset_index(drop=True),
                pd.Series(y_train),
            )
            X_train = X_train_res
            y_train = y_train_res.to_numpy()

        self.feature_pipeline.fit(X_train)
        train_features = self.feature_pipeline.transform(X_train)
        val_features = self.feature_pipeline.transform(X_val)
        test_features = self.feature_pipeline.transform(X_test)

        model = ModelFactory.create(model_type, self.config)
        sample_weight = self.imbalance_handler.get_sample_weights(y_train)

        run = self.tracker.start_run(run_name)
        self.tracker.log_params({
            "model_type": model_type,
            "imbalance_method": self.imbalance_handler.method,
            "test_size": test_size,
            "random_state": random_state,
        })

        if model_type in ("deepfm",):
            train_metrics = model.train(
                cat_indices=np.array(list(train_features["categorical_indices"].values())).T,
                numerical=train_features["numerical"],
                y=y_train,
            )
            val_proba = model.predict_proba(
                cat_indices=np.array(list(val_features["categorical_indices"].values())).T,
                numerical=val_features["numerical"],
            )
        elif model_type in ("wide_deep",):
            import warnings
            warnings.warn("Wide&Deep requires special feature setup")
            return {"status": "incomplete"}
        else:
            combined_train = np.hstack([
                train_features["hashed_features"],
                train_features["numerical"],
            ])
            combined_val = np.hstack([
                val_features["hashed_features"],
                val_features["numerical"],
            ])
            train_metrics = model.train(
                combined_train,
                y_train,
                X_val=combined_val,
                y_val=y_val,
            )

        combined_test = np.hstack([
            test_features["hashed_features"],
            test_features["numerical"],
        ])
        test_proba = model.predict_proba(combined_test)
        test_pred = (test_proba >= 0.5).astype(int)

        self.calibrator.fit(y_val, test_proba[:len(y_val)])
        test_proba_calibrated = self.calibrator.calibrate(test_proba)

        test_metrics = self.metrics_calculator.compute_all(
            y_test, test_pred, test_proba_calibrated
        )

        self.tracker.log_metrics(test_metrics)
        self.tracker.log_model(model, f"model_{model_type}")
        self.tracker.end_run()

        threshold, opt_metrics = CTRMetrics.find_optimal_threshold(
            y_test, test_proba_calibrated,
            method=self.config["evaluation"]["threshold_optimization"]["method"],
            cost_matrix=self.config["evaluation"]["threshold_optimization"].get("cost_matrix"),
        )

        result = {
            "model_type": model_type,
            "train_metrics": train_metrics,
            "test_metrics": test_metrics,
            "optimal_threshold": threshold,
            "threshold_metrics": opt_metrics,
            "calibrated": True,
            "status": "completed",
        }

        output_dir = Path(f"runs/{model_type}_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
        output_dir.mkdir(parents=True, exist_ok=True)
        model.save(str(output_dir / "model.pkl"))

        # Save fitted feature pipeline for inference-time use
        try:
            import pickle
            with open(output_dir / "feature_pipeline.pkl", "wb") as f:
                pickle.dump(self.feature_pipeline, f)
        except Exception as e:
            logger.warning(f"Could not save feature pipeline: {e}")

        with open(output_dir / "metrics.json", "w") as f:
            json.dump(result, f, indent=2, default=str)

        logger.info(f"Training completed. Test AUC: {test_metrics.get('auc', 'N/A'):.4f}")
        return result

    def cross_validate(
        self,
        df: pd.DataFrame,
        model_type: str = "lr",
        n_folds: int = 5,
    ) -> Dict:
        cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
        y = df[self.config["data"]["schema"]["label"]].to_numpy()
        X = df.drop(columns=[self.config["data"]["schema"]["label"]])

        fold_metrics = []
        for fold, (train_idx, val_idx) in enumerate(cv.split(X, y)):
            X_fold_train = X.iloc[train_idx]
            X_fold_val = X.iloc[val_idx]
            y_fold_train = y[train_idx]
            y_fold_val = y[val_idx]

            self.feature_pipeline.fit(X_fold_train)
            train_feats = self.feature_pipeline.transform(X_fold_train)
            val_feats = self.feature_pipeline.transform(X_fold_val)

            model = ModelFactory.create(model_type, self.config)
            combined_train = np.hstack([
                train_feats["hashed_features"],
                train_feats["numerical"],
            ])
            combined_val = np.hstack([
                val_feats["hashed_features"],
                val_feats["numerical"],
            ])
            model.train(combined_train, y_fold_train, X_val=combined_val, y_val=y_fold_val)

            val_proba = model.predict_proba(combined_val)
            val_pred = (val_proba >= 0.5).astype(int)
            metrics = self.metrics_calculator.compute_all(
                y_fold_val, val_pred, val_proba
            )
            metrics["fold"] = fold
            fold_metrics.append(metrics)
            logger.info(f"Fold {fold + 1}/{n_folds}: AUC = {metrics.get('auc', 'N/A'):.4f}")

        avg_metrics = {}
        for key in fold_metrics[0]:
            if key != "fold":
                vals = [m[key] for m in fold_metrics if m.get(key) is not None]
                if vals:
                    avg_metrics[f"mean_{key}"] = float(np.mean(vals))
                    avg_metrics[f"std_{key}"] = float(np.std(vals))

        return {
            "fold_metrics": fold_metrics,
            "average_metrics": avg_metrics,
            "n_folds": n_folds,
        }
