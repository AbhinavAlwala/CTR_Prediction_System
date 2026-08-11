import logging
from typing import Optional, Dict

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from models.base.base_model import BaseCTRModel

logger = logging.getLogger(__name__)


class LRModel(BaseCTRModel):
    def __init__(self, model_config: dict):
        super().__init__(model_config, "logistic_regression")
        self.lr_config = model_config["model"]["lr"]

    def build(self):
        self.model = LogisticRegression(
            penalty=self.lr_config.get("penalty", "l2"),
            C=self.lr_config.get("C", 1.0),
            solver=self.lr_config.get("solver", "lbfgs"),
            max_iter=self.lr_config.get("max_iter", 1000),
            class_weight=self.lr_config.get("class_weight", "balanced"),
            random_state=42,
            n_jobs=-1,
        )
        self.scaler = StandardScaler()
        logger.info("Logistic Regression model built")

    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> Dict[str, float]:
        X_train_scaled = self.scaler.fit_transform(X_train)
        self.model.fit(X_train_scaled, y_train)
        self._is_trained = True

        metrics = {}
        if X_val is not None and y_val is not None:
            X_val_scaled = self.scaler.transform(X_val)
            train_score = self.model.score(X_train_scaled, y_train)
            val_score = self.model.score(X_val_scaled, y_val)
            metrics["train_accuracy"] = train_score
            metrics["val_accuracy"] = val_score
            logger.info(
                f"LR Train acc: {train_score:.4f}, Val acc: {val_score:.4f}"
            )

        return metrics

    def predict(self, X: np.ndarray) -> np.ndarray:
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X_scaled = self.scaler.transform(X)
        return self.model.predict_proba(X_scaled)[:, 1]

    def save(self, path: str):
        """Save both the classifier and the scaler."""
        try:
            import cloudpickle as pickle
        except ImportError:
            import pickle
        with open(path, "wb") as f:
            pickle.dump({"model": self.model, "scaler": self.scaler}, f)
        logger.info(f"LR model saved to {path}")

    def load(self, path: str):
        """Load both the classifier and the scaler."""
        try:
            import cloudpickle as pickle
        except ImportError:
            import pickle
        with open(path, "rb") as f:
            data = pickle.load(f)
        if isinstance(data, dict):
            self.model = data["model"]
            self.scaler = data["scaler"]
        else:
            # Legacy format: just the classifier, scaler stays unfitted
            self.model = data
        self._is_trained = True
        logger.info(f"LR model loaded from {path}")
