import logging
from typing import Optional, Dict, List

import numpy as np
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class WideDeep(nn.Module):
    def __init__(
        self,
        num_wide_features: int,
        num_deep_features: int,
        embedding_dim: int = 16,
        hidden_units: List[int] = None,
        dropout: float = 0.3,
        num_numerical: int = 0,
    ):
        super().__init__()
        hidden_units = hidden_units or [512, 256, 128]

        self.embedding = nn.Embedding(num_deep_features, embedding_dim)
        self.wide = nn.Linear(num_wide_features, 1)

        deep_input_dim = num_deep_features * embedding_dim + num_numerical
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
        wide_input: torch.Tensor,
        deep_indices: torch.Tensor,
        numerical: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        wide_out = self.wide(wide_input)

        embeddings = self.embedding(deep_indices)
        deep_input = embeddings.view(embeddings.size(0), -1)
        if numerical is not None:
            deep_input = torch.cat([deep_input, numerical], dim=1)
        deep_out = self.deep(deep_input)

        return torch.sigmoid(wide_out + deep_out).squeeze(-1)


class WideDeepWrapper:
    def __init__(self, model_config: dict):
        self.config = model_config["model"]["wide_deep"]
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model: Optional[WideDeep] = None
        self._is_trained = False

    def build(
        self,
        num_wide_features: int,
        num_deep_features: int,
        num_numerical: int = 0,
    ):
        self.model = WideDeep(
            num_wide_features=num_wide_features,
            num_deep_features=num_deep_features,
            embedding_dim=self.config["deep"]["embedding_dim"],
            hidden_units=self.config["deep"]["hidden_units"],
            dropout=self.config["deep"]["dropout"],
            num_numerical=num_numerical,
        ).to(self.device)
        logger.info(
            f"Wide&Deep built: wide={num_wide_features}, deep={num_deep_features}"
        )

    def train(
        self,
        wide_input: np.ndarray,
        deep_indices: np.ndarray,
        y: np.ndarray,
        numerical: Optional[np.ndarray] = None,
        X_val_wide: Optional[np.ndarray] = None,
        X_val_deep: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        X_val_num: Optional[np.ndarray] = None,
    ) -> Dict[str, float]:
        import torch.optim as optim
        from torch.utils.data import DataLoader, TensorDataset

        wide_lr = self.config.get("wide_learning_rate", 0.01)
        deep_lr = self.config.get("learning_rate", 0.001)

        wide_params = list(self.model.wide.parameters())
        deep_params = list(self.model.deep.parameters()) + list(
            self.model.embedding.parameters()
        )

        optimizer = optim.Adam([
            {"params": wide_params, "lr": wide_lr},
            {"params": deep_params, "lr": deep_lr},
        ])
        criterion = nn.BCELoss()

        wide_t = torch.FloatTensor(wide_input).to(self.device)
        deep_t = torch.LongTensor(deep_indices).to(self.device)
        y_t = torch.FloatTensor(y).to(self.device)
        num_t = (
            torch.FloatTensor(numerical).to(self.device)
            if numerical is not None else None
        )

        dataset = TensorDataset(
            wide_t,
            deep_t,
            num_t if num_t is not None else torch.zeros(wide_t.size(0), 1),
            y_t,
        )
        loader = DataLoader(dataset, batch_size=1024, shuffle=True)

        self.model.train()
        epochs = 3
        for epoch in range(epochs):
            epoch_loss = 0.0
            for batch_w, batch_d, batch_n, batch_y in loader:
                optimizer.zero_grad()
                outputs = self.model(
                    batch_w,
                    batch_d,
                    batch_n if numerical is not None else None,
                )
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
            logger.info(f"Wide&Deep Epoch {epoch + 1}: loss = {epoch_loss / len(loader):.4f}")

        self._is_trained = True
        return {"final_loss": epoch_loss / len(loader)}

    def predict_proba(
        self,
        wide_input: np.ndarray,
        deep_indices: np.ndarray,
        numerical: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        self.model.eval()
        wide_t = torch.FloatTensor(wide_input).to(self.device)
        deep_t = torch.LongTensor(deep_indices).to(self.device)
        num_t = (
            torch.FloatTensor(numerical).to(self.device)
            if numerical is not None else None
        )
        with torch.no_grad():
            outputs = self.model(wide_t, deep_t, num_t)
        return outputs.cpu().numpy()

    def predict(
        self,
        wide_input: np.ndarray,
        deep_indices: np.ndarray,
        numerical: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        return (self.predict_proba(wide_input, deep_indices, numerical) > 0.5).astype(int)

    def save(self, path: str):
        torch.save(self.model.state_dict(), path)

    def load(
        self,
        path: str,
        num_wide_features: int,
        num_deep_features: int,
        num_numerical: int = 0,
    ):
        self.build(num_wide_features, num_deep_features, num_numerical)
        self.model.load_state_dict(torch.load(path, map_location=self.device))
        self._is_trained = True

    @property
    def is_trained(self) -> bool:
        return self._is_trained
