import pytest
import numpy as np
from evaluation.metrics import CTRMetrics, ModelCalibrator


class TestCTRMetrics:
    @pytest.fixture
    def metrics(self):
        config = {"evaluation": {"metrics": ["auc", "logloss", "accuracy", "f1"]}}
        return CTRMetrics(config)

    def test_perfect_predictions(self, metrics):
        y_true = np.array([0, 0, 1, 1])
        y_pred = np.array([0, 0, 1, 1])
        y_proba = np.array([0.1, 0.2, 0.9, 0.8])
        result = metrics.compute_all(y_true, y_pred, y_proba)
        assert result["auc"] == 1.0
        assert result["accuracy"] == 1.0
        assert result["f1"] == 1.0

    def test_random_predictions(self, metrics):
        np.random.seed(42)
        y_true = np.random.randint(0, 2, 1000)
        y_proba = np.random.rand(1000)
        y_pred = (y_proba >= 0.5).astype(int)
        result = metrics.compute_all(y_true, y_pred, y_proba)
        assert 0.4 < result["auc"] < 0.6

    def test_threshold_optimization(self):
        y_true = np.array([0]*80 + [1]*20)
        y_proba = np.random.rand(100)
        threshold, opt = CTRMetrics.find_optimal_threshold(
            y_true, y_proba, method="youden_j"
        )
        assert 0 < threshold < 1
        assert "f1" in opt
