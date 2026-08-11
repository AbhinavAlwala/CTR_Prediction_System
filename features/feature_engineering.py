import hashlib
from typing import List, Tuple, Optional, Dict, Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler, OneHotEncoder
from sklearn.base import BaseEstimator, TransformerMixin


class FeatureHasher(BaseEstimator, TransformerMixin):
    def __init__(self, num_buckets: int = 1000000, hash_algo: str = "murmur3"):
        self.num_buckets = num_buckets
        self.hash_algo = hash_algo

    def _hash_feature(self, value: str) -> int:
        if self.hash_algo == "murmur3":
            return int(hashlib.sha256(value.encode()).hexdigest(), 16) % self.num_buckets
        return hash(value) % self.num_buckets

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        result = np.zeros((X.shape[0], self.num_buckets), dtype=np.float32)
        for idx, (_, row) in enumerate(X.iterrows()):
            for col in X.columns:
                val = str(row[col])
                bucket = self._hash_feature(f"{col}:{val}")
                result[idx, bucket] = 1.0
        return result


class EmbeddingFeatureProcessor(BaseEstimator, TransformerMixin):
    def __init__(
        self,
        embedding_config: Dict[str, dict],
        dim: int = 64,
        combiner: str = "mean",
    ):
        if isinstance(embedding_config, list):
            cfg_dict = {}
            for item in embedding_config:
                if isinstance(item, dict):
                    cfg_dict.update(item)
            embedding_config = cfg_dict
        self.embedding_config = embedding_config
        self.dim = dim
        self.combiner = combiner
        self.encoders: Dict[str, LabelEncoder] = {}
        self.vocab_sizes: Dict[str, int] = {}

    def fit(self, X: pd.DataFrame, y=None):
        for col, config in self.embedding_config.items():
            if col in X.columns:
                le = LabelEncoder()
                le.fit(X[col].astype(str).fillna("__NULL__"))
                self.encoders[col] = le
                self.vocab_sizes[col] = min(
                    len(le.classes_), config.get("vocab_size", 10000000)
                )
        return self

    def transform(self, X: pd.DataFrame) -> Dict[str, np.ndarray]:
        indices = {}
        for col in self.embedding_config:
            if col in X.columns:
                le = self.encoders[col]
                s = X[col].astype(str).fillna("__NULL__")
                unks = ~s.isin(le.classes_)
                s_safe = s.where(~unks, le.classes_[0])
                encoded = le.transform(s_safe)
                encoded = np.clip(
                    encoded, 0, self.vocab_sizes[col] - 1
                )
                encoded[unks.values] = 0
                indices[col] = encoded
        return indices


class NumericalFeatureProcessor(BaseEstimator, TransformerMixin):
    def __init__(self, clip_range: Tuple[float, float] = (-3.0, 3.0)):
        self.clip_range = clip_range
        self.scaler = StandardScaler()
        self.feature_names: List[str] = []

    def fit(self, X: pd.DataFrame, y=None):
        self.feature_names = X.columns.tolist()
        self.scaler.fit(X.fillna(X.median()))
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        X_filled = X[self.feature_names].fillna(X[self.feature_names].median())
        scaled = self.scaler.transform(X_filled)
        return np.clip(scaled, self.clip_range[0], self.clip_range[1])


class CrossFeatureGenerator(BaseEstimator, TransformerMixin):
    def __init__(self, cross_pairs: List[Tuple[str, str]]):
        self.cross_pairs = cross_pairs
        self.encoders: Dict[str, LabelEncoder] = {}

    def fit(self, X: pd.DataFrame, y=None):
        for pair in self.cross_pairs:
            col_name = f"{pair[0]}__{pair[1]}"
            le = LabelEncoder()
            combined = X[pair[0]].astype(str) + "__" + X[pair[1]].astype(str)
            le.fit(combined)
            self.encoders[col_name] = le
        return self

    def transform(self, X: pd.DataFrame) -> Dict[str, np.ndarray]:
        result = {}
        for pair in self.cross_pairs:
            col_name = f"{pair[0]}__{pair[1]}"
            le = self.encoders[col_name]
            combined = X[pair[0]].astype(str) + "__" + X[pair[1]].astype(str)
            unks = ~combined.isin(le.classes_)
            combined_safe = combined.where(~unks, le.classes_[0])
            encoded = le.transform(combined_safe)
            encoded[unks.values] = 0
            result[col_name] = encoded
        return result


class FeaturePipeline(BaseEstimator, TransformerMixin):
    def __init__(self, config: dict):
        self.config = config
        self.categorical_processor = EmbeddingFeatureProcessor(
            embedding_config=config["data"]["schema"]["embedding_features"],
            dim=config["features"]["embeddings"]["dimension"],
        )
        self.numerical_processor = NumericalFeatureProcessor(
            clip_range=tuple(config["features"]["normalizer"]["clip_range"])
        )
        self.cross_processor = CrossFeatureGenerator(
            cross_pairs=[
                tuple(p) for p in config["features"]["cross_features"]
            ]
        )
        self.feature_hasher = FeatureHasher(
            num_buckets=config["features"]["hashing"]["num_buckets"],
            hash_algo=config["features"]["hashing"]["hash_algo"],
        )
        self.cat_features: List[str] = []
        self.num_features: List[str] = []

    def fit(self, X: pd.DataFrame, y=None):
        schema = self.config["data"]["schema"]
        self.cat_features = schema["categorical_features"]
        self.num_features = schema["numerical_features"]

        cat_df = X[self.cat_features]
        num_df = X[self.num_features]

        self.categorical_processor.fit(cat_df)
        self.numerical_processor.fit(num_df)
        self.cross_processor.fit(X)

        return self

    def transform(self, X: pd.DataFrame) -> dict:
        cat_df = X[self.cat_features]
        num_df = X[self.num_features]

        return {
            "categorical_indices": self.categorical_processor.transform(cat_df),
            "numerical": self.numerical_processor.transform(num_df),
            "cross_features": self.cross_processor.transform(X),
            "hashed_features": self.feature_hasher.transform(cat_df),
        }

    def fit_transform(self, X: pd.DataFrame, y=None, **fit_params):
        self.fit(X, y)
        return self.transform(X)
