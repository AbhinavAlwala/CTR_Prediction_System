import logging
from typing import Optional, Dict, Any

import numpy as np
import pandas as pd

from models.base.base_model import BaseCTRModel

logger = logging.getLogger(__name__)


class XGBoostModel(BaseCTRModel):
    def __init__(self, model_config: dict):
        super().__init__(model_config, "xgboost")
        self.xgb_config = model_config["model"]["xgboost"]

    def build(self):
        import xgboost as xgb
        self.model = xgb.XGBClassifier(
            max_depth=self.xgb_config.get("max_depth", 8),
            learning_rate=self.xgb_config.get("learning_rate", 0.05),
            n_estimators=self.xgb_config.get("n_estimators", 500),
            subsample=self.xgb_config.get("subsample", 0.8),
            colsample_bytree=self.xgb_config.get("colsample_bytree", 0.7),
            min_child_weight=self.xgb_config.get("min_child_weight", 5),
            gamma=self.xgb_config.get("gamma", 0.1),
            reg_alpha=self.xgb_config.get("reg_alpha", 0.01),
            reg_lambda=self.xgb_config.get("reg_lambda", 0.1),
            scale_pos_weight=self.xgb_config.get("scale_pos_weight", 1.0),
            eval_metric=self.xgb_config.get("eval_metric", "auc"),
            early_stopping_rounds=self.xgb_config.get("early_stopping_rounds", 50),
            tree_method=self.xgb_config.get("tree_method", "hist"),
            random_state=42,
            n_jobs=-1,
        )
        logger.info("XGBoost model built")

    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> Dict[str, float]:
        eval_set = [(X_train, y_train)]
        eval_metric_ = self.xgb_config.get("eval_metric", "auc")
        if X_val is not None and y_val is not None:
            eval_set.append((X_val, y_val))

        self.model.fit(
            X_train,
            y_train,
            eval_set=eval_set,
            verbose=False,
        )
        self._is_trained = True

        metrics = {}
        if hasattr(self.model, "best_score"):
            metrics["best_score"] = self.model.best_score
        if hasattr(self.model, "best_iteration"):
            metrics["best_iteration"] = self.model.best_iteration

        results = self.model.evals_result()
        for k, v in results.items():
            for metric_name, values in v.items():
                metrics[f"{k}_{metric_name}"] = values[-1]

        return metrics

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)[:, 1]

    def get_feature_importance(self) -> Optional[pd.DataFrame]:
        if not self._is_trained or self.model is None:
            return None
        importance = self.model.feature_importances_
        return pd.DataFrame({
            "feature": [f"f{i}" for i in range(len(importance))],
            "importance": importance,
        }).sort_values("importance", ascending=False)


class LightGBMModel(BaseCTRModel):
    def __init__(self, model_config: dict):
        super().__init__(model_config, "lightgbm")
        self.lgb_config = model_config["model"]["lightgbm"]

    def build(self):
        import lightgbm as lgb
        self.model = lgb.LGBMClassifier(
            num_leaves=self.lgb_config.get("num_leaves", 127),
            learning_rate=self.lgb_config.get("learning_rate", 0.05),
            n_estimators=self.lgb_config.get("n_estimators", 500),
            subsample=self.lgb_config.get("subsample", 0.8),
            colsample_bytree=self.lgb_config.get("colsample_bytree", 0.7),
            min_child_samples=self.lgb_config.get("min_child_samples", 20),
            reg_alpha=self.lgb_config.get("reg_alpha", 0.01),
            reg_lambda=self.lgb_config.get("reg_lambda", 0.1),
            scale_pos_weight=self.lgb_config.get("scale_pos_weight", 1.0),
            boosting_type=self.lgb_config.get("boosting_type", "gbdt"),
            objective=self.lgb_config.get("objective", "binary"),
            metric=self.lgb_config.get("metric", "auc"),
            early_stopping_round=self.lgb_config.get("early_stopping_rounds", 50),
            verbosity=-1,
            random_state=42,
            n_jobs=-1,
        )
        logger.info("LightGBM model built")

    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> Dict[str, float]:
        eval_X, eval_y = None, None
        if X_val is not None and y_val is not None:
            eval_X = [X_val]
            eval_y = [y_val]

        self.model.fit(
            X_train,
            y_train,
            eval_X=eval_X,
            eval_y=eval_y,
        )
        self._is_trained = True

        metrics = {}
        if hasattr(self.model, "best_score_"):
            metrics["best_score"] = float(
                list(self.model.best_score_.values())[0].get(
                    list(list(self.model.best_score_.values())[0].keys())[0], 0
                )
            )
        if hasattr(self.model, "best_iteration_"):
            metrics["best_iteration"] = self.model.best_iteration_

        return metrics

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)[:, 1]

    def get_feature_importance(self) -> Optional[pd.DataFrame]:
        if not self._is_trained or self.model is None:
            return None
        importance = self.model.feature_importances_
        return pd.DataFrame({
            "feature": [f"f{i}" for i in range(len(importance))],
            "importance": importance,
        }).sort_values("importance", ascending=False)
