import logging
from typing import Optional, Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


class FactorizationMachine(nn.Module):
    def __init__(self, num_fields: int, embedding_dim: int):
        super().__init__()
        self.num_fields = num_fields
        self.embedding_dim = embedding_dim
        self.bias = nn.Parameter(torch.zeros(1))
        self.linear = nn.Linear(num_fields * embedding_dim, 1)

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        sum_squared = torch.pow(embeddings.sum(dim=1), 2)
        squared_sum = (embeddings ** 2).sum(dim=1)
        interaction = 0.5 * (sum_squared - squared_sum).sum(dim=1, keepdim=True)
        linear = self.linear(embeddings.view(embeddings.size(0), -1))
        return linear + interaction + self.bias


class DeepFM(nn.Module):
    def __init__(
        self,
        num_features: int,
        embedding_dim: int = 16,
        hidden_units: List[int] = None,
        dropout: float = 0.2,
        num_numerical: int = 0,
    ):
        super().__init__()
        self.num_features = num_features
        self.embedding_dim = embedding_dim
        hidden_units = hidden_units or [256, 128, 64]

        self.embedding = nn.Embedding(num_features, embedding_dim)
        self.fm = FactorizationMachine(num_features, embedding_dim)

        deep_input_dim = num_features * embedding_dim + num_numerical
        deep_layers = []
        for units in hidden_units:
            deep_layers.append(nn.Linear(deep_input_dim, units))
            deep_layers.append(nn.BatchNorm1d(units))
            deep_layers.append(nn.ReLU())
            deep_layers.append(nn.Dropout(dropout))
            deep_input_dim = units
        deep_layers.append(nn.Linear(deep_input_dim, 1))
        self.deep = nn.Sequential(*deep_layers)

    def forward(
        self,
        categorical_indices: torch.Tensor,
        numerical: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        embeddings = self.embedding(categorical_indices)
        fm_out = self.fm(embeddings)

        deep_input = embeddings.view(embeddings.size(0), -1)
        if numerical is not None:
            deep_input = torch.cat([deep_input, numerical], dim=1)
        deep_out = self.deep(deep_input)

        return torch.sigmoid(fm_out + deep_out).squeeze(-1)


class DeepFMWrapper:
    def __init__(self, model_config: dict):
        self.config = model_config["model"]["deepfm"]
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model: Optional[DeepFM] = None
        self._is_trained = False

    def build(self, num_features: int, num_numerical: int = 0):
        self.model = DeepFM(
            num_features=num_features,
            embedding_dim=self.config.get("embedding_dim", 16),
            hidden_units=self.config.get("hidden_units", [256, 128, 64]),
            dropout=self.config.get("dropout", 0.2),
            num_numerical=num_numerical,
        ).to(self.device)
        logger.info(f"DeepFM built with {num_features} features on {self.device}")

    def train(
        self,
        cat_indices: np.ndarray,
        numerical: Optional[np.ndarray],
        y: np.ndarray,
        X_val_cat: Optional[np.ndarray] = None,
        X_val_num: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> Dict[str, float]:
        import torch.optim as optim
        from torch.utils.data import DataLoader, TensorDataset

        lr = self.config.get("learning_rate", 0.001)
        optimizer = optim.Adam(self.model.parameters(), lr=lr)
        criterion = nn.BCELoss()

        cat_t = torch.LongTensor(cat_indices).to(self.device)
        y_t = torch.FloatTensor(y).to(self.device)
        num_t = torch.FloatTensor(numerical).to(self.device) if numerical is not None else None

        dataset = TensorDataset(
            cat_t,
            num_t if num_t is not None else torch.zeros(cat_t.size(0), 1),
            y_t,
        )
        loader = DataLoader(dataset, batch_size=1024, shuffle=True)

        self.model.train()
        for epoch in range(3):
            epoch_loss = 0.0
            for batch_cat, batch_num, batch_y in loader:
                optimizer.zero_grad()
                outputs = self.model(
                    batch_cat,
                    batch_num if numerical is not None else None,
                )
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
            logger.info(f"DeepFM Epoch {epoch + 1}: loss = {epoch_loss / len(loader):.4f}")

        self._is_trained = True
        return {"final_loss": epoch_loss / len(loader)}

    def predict_proba(
        self,
        cat_indices: np.ndarray,
        numerical: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        self.model.eval()
        cat_t = torch.LongTensor(cat_indices).to(self.device)
        num_t = torch.FloatTensor(numerical).to(self.device) if numerical is not None else None
        with torch.no_grad():
            outputs = self.model(cat_t, num_t)
        return outputs.cpu().numpy()

    def predict(
        self,
        cat_indices: np.ndarray,
        numerical: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        return (self.predict_proba(cat_indices, numerical) > 0.5).astype(int)

    def save(self, path: str):
        torch.save(self.model.state_dict(), path)

    def load(self, path: str, num_features: int, num_numerical: int = 0):
        self.build(num_features, num_numerical)
        self.model.load_state_dict(torch.load(path, map_location=self.device))
        self._is_trained = True

    @property
    def is_trained(self) -> bool:
        return self._is_trained
