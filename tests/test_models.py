import pytest
import numpy as np

from models.lr.logistic_regression import LRModel
from models.gbdt.gradient_boosted import XGBoostModel


class TestLRModel:
    @pytest.fixture
    def config(self):
        return {
            "model": {
                "lr": {
                    "penalty": "l2",
                    "C": 1.0,
                    "solver": "lbfgs",
                    "max_iter": 100,
                    "class_weight": "balanced",
                }
            }
        }

    def test_build_and_train(self, config):
        model = LRModel(config)
        model.build()
        X = np.random.randn(100, 10)
        y = np.random.randint(0, 2, 100)
        metrics = model.train(X, y)
        assert model.is_trained
        preds = model.predict(X[:5])
        assert len(preds) == 5
        proba = model.predict_proba(X[:5])
        assert np.all((proba >= 0) & (proba <= 1))


class TestXGBoostModel:
    @pytest.fixture
    def config(self):
        return {
            "model": {
                "xgboost": {
                    "max_depth": 3,
                    "learning_rate": 0.1,
                    "n_estimators": 10,
                    "eval_metric": "logloss",
                    "early_stopping_rounds": 5,
                    "tree_method": "hist",
                }
            }
        }

    def test_build_and_train(self, config):
        model = XGBoostModel(config)
        model.build()
        X = np.random.randn(100, 5)
        y = np.random.randint(0, 2, 100)
        metrics = model.train(X, y)
        assert model.is_trained
        preds = model.predict(X[:5])
        assert len(preds) == 5
