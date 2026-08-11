import abc
import logging
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class BaseCTRModel(abc.ABC):
    def __init__(self, model_config: dict, model_name: str):
        self.model_config = model_config
        self.model_name = model_name
        self.model: Any = None
        self._is_trained = False

    @abc.abstractmethod
    def build(self):
        pass

    @abc.abstractmethod
    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> Dict[str, float]:
        pass

    @abc.abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        pass

    @abc.abstractmethod
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        pass

    def save(self, path: str):
        try:
            import cloudpickle as pickle
        except ImportError:
            import pickle
        with open(path, "wb") as f:
            pickle.dump(self.model, f)
        logger.info(f"Model saved to {path}")

    def load(self, path: str):
        try:
            import cloudpickle as pickle
        except ImportError:
            import pickle
        with open(path, "rb") as f:
            self.model = pickle.load(f)
        self._is_trained = True
        logger.info(f"Model loaded from {path}")

    @property
    def is_trained(self) -> bool:
        return self._is_trained

    def get_feature_importance(self) -> Optional[pd.DataFrame]:
        return None
