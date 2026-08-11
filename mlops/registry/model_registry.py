import logging
from typing import Optional, Dict, List
from datetime import datetime

logger = logging.getLogger(__name__)


class ModelRegistry:
    def __init__(self, config: dict):
        self.config = config["mlops"]["model_registry"]
        self.backend = self.config.get("backend", "mlflow")
        self.tracking_uri = config["training"]["experiment_tracking"].get(
            "tracking_uri", "http://mlflow-server:5000"
        )
        self.staging_threshold = self.config.get("staging_threshold_auc", 0.75)
        self.prod_threshold = self.config.get("production_threshold_auc", 0.78)
        self.max_versions = self.config.get("max_versions", 5)
        self._client = None

    @property
    def client(self):
        if self._client is None:
            import mlflow.tracking
            self._client = mlflow.tracking.MlflowClient(self.tracking_uri)
        return self._client

    def register_model(
        self,
        model_name: str,
        run_id: str,
        metrics: dict,
        model_path: str = "model",
    ) -> str:
        import mlflow
        result = mlflow.register_model(
            f"runs:/{run_id}/{model_path}",
            model_name,
        )
        version = result.version

        tags = {
            "auc": str(metrics.get("auc", 0)),
            "logloss": str(metrics.get("logloss", 0)),
            "model_type": metrics.get("model_type", "unknown"),
            "registered_at": datetime.now().isoformat(),
        }
        self.client.set_model_version_tags(model_name, version, tags)

        auc = metrics.get("auc", 0)
        if auc >= self.prod_threshold:
            self.client.transition_model_version_stage(
                model_name, version, "Production"
            )
        elif auc >= self.staging_threshold:
            self.client.transition_model_version_stage(
                model_name, version, "Staging"
            )
        else:
            self.client.transition_model_version_stage(
                model_name, version, "None"
            )

        self._cleanup_old_versions(model_name)
        logger.info(f"Registered {model_name} v{version} (AUC={auc:.4f})")
        return version

    def get_best_model(
        self, model_name: str, stage: str = "Production"
    ) -> Optional[Dict]:
        versions = self.client.get_latest_versions(model_name, stages=[stage])
        if not versions:
            versions = self.client.get_latest_versions(model_name, stages=["Staging"])
        if not versions:
            return None

        best = versions[0]
        return {
            "name": model_name,
            "version": best.version,
            "stage": best.current_stage,
            "run_id": best.run_id,
            "tags": best.tags,
        }

    def promote_to_production(self, model_name: str, version: str):
        self.client.transition_model_version_stage(
            model_name, version, "Production"
        )
        logger.info(f"Promoted {model_name} v{version} to Production")

    def _cleanup_old_versions(self, model_name: str):
        versions = self.client.search_model_versions(f"name='{model_name}'")
        non_prod = [
            v for v in versions
            if v.current_stage != "Production"
            and v.current_stage != "Staging"
        ]
        if len(non_prod) > self.max_versions:
            to_delete = sorted(non_prod, key=lambda v: v.last_updated_timestamp)[
                : len(non_prod) - self.max_versions
            ]
            for v in to_delete:
                self.client.delete_model_version(model_name, v.version)
                logger.info(f"Cleaned up {model_name} v{v.version}")


class ModelVersionManager:
    def __init__(self, registry: ModelRegistry):
        self.registry = registry
        self.active_versions: Dict[str, str] = {}

    def deploy_canary(
        self,
        model_name: str,
        version: str,
        traffic_percent: float = 0.05,
    ):
        self.active_versions[model_name] = version

    def rollback(self, model_name: str) -> Optional[str]:
        version = self.registry.client.get_latest_versions(
            model_name, stages=["Production"]
        )
        if version:
            prev_stage = (
                "Staging" if version[0].current_stage == "Production" else "None"
            )
            self.registry.client.transition_model_version_stage(
                model_name, version[0].version, prev_stage
            )
            return version[0].version
        return None

    def can_auto_promote(self, model_name: str, metrics: dict) -> bool:
        if not self.registry.config.get("auto_promote", False):
            return False
        auc = metrics.get("auc", 0)
        best = self.registry.get_best_model(model_name, "Production")
        if best is None:
            return auc >= self.registry.prod_threshold
        best_auc = float(best["tags"].get("auc", 0))
        return auc > best_auc + 0.01
