import pytest
import numpy as np
import pandas as pd

from features.feature_engineering import (
    FeatureHasher,
    NumericalFeatureProcessor,
    CrossFeatureGenerator,
)


class TestFeatureHasher:
    def test_hash_consistency(self):
        hasher = FeatureHasher(num_buckets=1000)
        df = pd.DataFrame({"col1": ["a", "b"], "col2": ["x", "y"]})
        result = hasher.transform(df)
        assert result.shape == (2, 1000)
        assert result[0].sum() == 2

    def test_reproducible(self):
        hasher = FeatureHasher(num_buckets=1000)
        df = pd.DataFrame({"col1": ["test_value"]})
        r1 = hasher.transform(df)
        r2 = hasher.transform(df)
        np.testing.assert_array_equal(r1, r2)


class TestNumericalProcessor:
    def test_scaling(self):
        processor = NumericalFeatureProcessor(clip_range=(-3, 3))
        df = pd.DataFrame({"f1": [1.0, 2.0, 3.0, 4.0, 5.0]})
        processor.fit(df)
        result = processor.transform(df)
        assert result.shape == (5, 1)
        assert abs(result.mean()) < 1e-10

    def test_clipping(self):
        processor = NumericalFeatureProcessor(clip_range=(-2, 2))
        df = pd.DataFrame({"f1": [-100, 0, 100]})
        processor.fit(df)
        result = processor.transform(df)
        assert result.min() >= -2
        assert result.max() <= 2


class TestCrossFeatureGenerator:
    def test_cross_generation(self):
        generator = CrossFeatureGenerator(cross_pairs=[("a", "b")])
        df = pd.DataFrame({"a": ["x", "y"], "b": ["1", "2"]})
        generator.fit(df)
        result = generator.transform(df)
        assert "a__b" in result
        assert len(result["a__b"]) == 2
