import logging
from typing import Dict, Any, List, Optional

from models.base.base_model import BaseCTRModel
from models.lr.logistic_regression import LRModel
from models.gbdt.gradient_boosted import XGBoostModel, LightGBMModel
from models.deepfm.deepfm_model import DeepFMWrapper
from models.wide_deep.wide_deep_model import WideDeepWrapper

logger = logging.getLogger(__name__)


class ModelFactory:
    _registry: Dict[str, Any] = {}

    @classmethod
    def register(cls, name: str, model_cls: Any):
        cls._registry[name] = model_cls

    @classmethod
    def create(cls, model_type: str, config: dict) -> Any:
        model_map = {
            "lr": LRModel,
            "xgboost": XGBoostModel,
            "lightgbm": LightGBMModel,
            "deepfm": DeepFMWrapper,
            "wide_deep": WideDeepWrapper,
        }
        model_cls = model_map.get(model_type) or cls._registry.get(model_type)
        if model_cls is None:
            raise ValueError(f"Unknown model type: {model_type}. Available: {list(model_map.keys())}")

        instance = model_cls(config)
        instance.build()
        logger.info(f"Created model: {model_type}")
        return instance

    @classmethod
    def list_available(cls) -> List[str]:
        return ["lr", "xgboost", "lightgbm", "deepfm", "wide_deep"] + list(cls._registry.keys())


ModelFactory.register("lr", LRModel)
ModelFactory.register("xgboost", XGBoostModel)
ModelFactory.register("lightgbm", LightGBMModel)
ModelFactory.register("deepfm", DeepFMWrapper)
ModelFactory.register("wide_deep", WideDeepWrapper)
