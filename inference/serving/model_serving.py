import logging
import time
from typing import Optional, Dict, Any
from dataclasses import dataclass
from threading import Lock
from functools import lru_cache

import numpy as np
import pandas as pd

from features.feature_engineering import FeaturePipeline
from models.model_factory import ModelFactory
from evaluation.metrics import ModelCalibrator

logger = logging.getLogger(__name__)


@dataclass
class ModelVersion:
    model: Any
    model_type: str
    version: str
    threshold: float
    loaded_at: float
    calibrator: Optional[Any] = None


class ModelRegistryClient:
    def __init__(self, registry_uri: str = "http://mlflow-server:5000"):
        self.registry_uri = registry_uri

    def get_latest_version(self, model_name: str, stage: str = "Production") -> str:
        import mlflow.tracking
        client = mlflow.tracking.MlflowClient(self.registry_uri)
        latest = client.get_latest_versions(model_name, stages=[stage])
        if not latest:
            raise ValueError(f"No model found: {model_name} in {stage}")
        return latest[0].version

    def download_model(self, model_name: str, version: str) -> str:
        import mlflow.tracking
        client = mlflow.tracking.MlflowClient(self.registry_uri)
        return client.download_artifacts(
            f"models:/{model_name}/{version}", ""
        )


class ModelRouter:
    def __init__(self, config: dict):
        self.config = config
        self.versions: Dict[str, ModelVersion] = {}
        self.lock = Lock()
        self.feature_pipeline = FeaturePipeline(config)
        self.registry_client = ModelRegistryClient(
            config["training"]["experiment_tracking"].get(
                "tracking_uri", "http://mlflow-server:5000"
            )
        )
        self._default_model: Optional[ModelVersion] = None

    def load_version(
        self,
        model_name: str,
        version: str,
        model_type: str,
        threshold: float = 0.5,
        calibrator_path: Optional[str] = None,
    ):
        model = ModelFactory.create(model_type, self.config)
        model_path = self.registry_client.download_model(model_name, version)
        model.load(f"{model_path}/model.pkl")

        calibrator = None
        if calibrator_path:
            import cloudpickle as pickle
            with open(calibrator_path, "rb") as f:
                calibrator = pickle.load(f)

        mv = ModelVersion(
            model=model,
            model_type=model_type,
            version=version,
            threshold=threshold,
            loaded_at=time.time(),
            calibrator=calibrator,
        )

        with self.lock:
            self.versions[f"{model_name}:{version}"] = mv
            if self._default_model is None:
                self._default_model = mv

        logger.info(f"Loaded {model_name} v{version} ({model_type})")

    def predict(
        self,
        features: pd.DataFrame,
        model_key: Optional[str] = None,
    ) -> np.ndarray:
        mv = self._resolve_model(model_key)
        feats = self.feature_pipeline.transform(features)
        combined = np.hstack([feats["hashed_features"], feats["numerical"]])
        proba = mv.model.predict_proba(combined)

        if mv.calibrator is not None:
            proba = mv.calibrator.calibrate(proba)

        return proba

    def predict_with_threshold(
        self,
        features: pd.DataFrame,
        model_key: Optional[str] = None,
    ) -> tuple:
        proba = self.predict(features, model_key)
        mv = self._resolve_model(model_key)
        return proba, (proba >= mv.threshold).astype(int)

    def _resolve_model(self, model_key: Optional[str] = None) -> ModelVersion:
        if model_key:
            if model_key in self.versions:
                return self.versions[model_key]
            raise KeyError(f"Model version not loaded: {model_key}")
        if self._default_model is None:
            raise RuntimeError("No model loaded")
        return self._default_model

    def swap_default(self, model_key: str):
        with self.lock:
            if model_key not in self.versions:
                raise KeyError(f"Model not found: {model_key}")
            self._default_model = self.versions[model_key]
        logger.info(f"Default model switched to {model_key}")

    def list_loaded(self) -> Dict[str, str]:
        return {
            k: f"{v.model_type} v{v.version}"
            for k, v in self.versions.items()
        }
