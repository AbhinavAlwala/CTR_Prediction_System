import pytest
import numpy as np
import pandas as pd
from mlops.monitoring.drift_detector import DriftDetector


class TestDriftDetector:
    @pytest.fixture
    def config(self):
        return {
            "monitoring": {
                "drift_detection": {
                    "method": "psi",
                    # Use a generous threshold so same-distribution samples
                    # (small n=100 vs ref n=1000) don't randomly trigger drift
                    "psi_threshold": 0.25,
                    "window_size": 1000,
                },
                "performance": {
                    "evaluation_frequency_hours": 6,
                    "alert_threshold_auc_drop": 0.02,
                },
                "logging": {},
            }
        }

    def test_no_drift(self, config):
        rng = np.random.default_rng(42)
        detector = DriftDetector(config)
        ref = rng.normal(0, 1, 1000)
        detector.set_reference("feature_a", ref)
        # Same distribution → PSI should be well below 0.25
        df = pd.DataFrame({"feature_a": rng.normal(0, 1, 500)})
        result = detector.detect_drift(df, rng.random(500))
        assert not result["feature_a"]["drift_detected"], (
            f"Expected no drift but got PSI={result['feature_a']['score']:.4f}"
        )

    def test_drift_detected(self, config):
        rng = np.random.default_rng(42)
        detector = DriftDetector(config)
        ref = rng.normal(0, 1, 1000)
        detector.set_reference("feature_a", ref)
        # Mean shifted by 10 std → massive drift, PSI >> 0.25
        df = pd.DataFrame({"feature_a": rng.normal(10, 1, 500)})
        result = detector.detect_drift(df, rng.random(500))
        assert result["feature_a"]["drift_detected"], (
            f"Expected drift but got PSI={result['feature_a']['score']:.4f}"
        )
