"""
TSGRU: TimeMixer-enhanced GRU model for temporal feature extraction.

Borrows two key mechanisms from TimeMixer and injects them into GRU:
1. Multi-Scale Mixing: downsample input at multiple time scales (e.g. 1d/5d/20d),
   extract features at each granularity, then fuse them.
2. Series Decomposition: separate trend and seasonal components via moving average,
   model them independently, then merge.

Two operating modes:
- Standard prediction: output scalar score per stock-date
- Hidden vector extraction: output GRU hidden state for downstream ensemble
"""

import copy
import logging

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from qlib.model.base import Model
from qlib.data.dataset import DatasetH

logger = logging.getLogger(__name__)


class SeriesDecomposition(nn.Module):
    """Decompose time series into trend and seasonal via moving average."""

    def __init__(self, kernel_size: int = 25):
        super().__init__()
        padding = (kernel_size - 1) // 2
        self.avg_pool = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=padding)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: (batch, seq_len, features)
        trend = self.avg_pool(x.permute(0, 2, 1)).permute(0, 2, 1)
        seasonal = x - trend
        return trend, seasonal


class MultiScaleEncoder(nn.Module):
    """Encode input at multiple time scales and fuse the representations."""

    def __init__(self, d_feat: int, hidden_size: int, num_layers: int,
                 scales: list[int], dropout: float = 0.1):
        super().__init__()
        self.scales = scales
        self.gru_branches = nn.ModuleList([
            nn.GRU(
                input_size=d_feat,
                hidden_size=hidden_size,
                num_layers=num_layers,
                batch_first=True,
                dropout=dropout if num_layers > 1 else 0.0,
            )
            for _ in scales
        ])
        self.fusion = nn.Linear(hidden_size * len(scales), hidden_size)
        self.norm = nn.LayerNorm(hidden_size)

    def _downsample(self, x: torch.Tensor, scale: int) -> torch.Tensor:
        if scale == 1:
            return x
        b, t, f = x.shape
        trim = (t // scale) * scale
        x_trim = x[:, :trim, :]
        x_reshape = x_trim.reshape(b, trim // scale, scale, f)
        return x_reshape.mean(dim=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        branch_outputs = []
        for scale, gru in zip(self.scales, self.gru_branches):
            x_scaled = self._downsample(x, scale)
            _, h_n = gru(x_scaled)
            branch_outputs.append(h_n[-1])  # last layer: (batch, hidden)

        concat = torch.cat(branch_outputs, dim=-1)
        fused = self.fusion(concat)
        return self.norm(fused)


class TSGRUNet(nn.Module):
    """
    Full TSGRU network:
    1. Series decomposition -> trend + seasonal
    2. Multi-scale GRU encoding for each component
    3. Gated fusion -> hidden vector -> optional projection to scalar
    """

    def __init__(self, d_feat: int = 6, hidden_size: int = 64, num_layers: int = 2,
                 scales: list[int] = None, decomp_kernel: int = 25, dropout: float = 0.1):
        super().__init__()
        if scales is None:
            scales = [1, 5, 20]

        self.decomposition = SeriesDecomposition(kernel_size=decomp_kernel)
        self.trend_encoder = MultiScaleEncoder(d_feat, hidden_size, num_layers, scales, dropout)
        self.seasonal_encoder = MultiScaleEncoder(d_feat, hidden_size, num_layers, scales, dropout)

        self.gate = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.Sigmoid(),
        )
        self.merge = nn.Linear(hidden_size * 2, hidden_size)
        self.norm = nn.LayerNorm(hidden_size)
        self.projection = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor, extract_hidden: bool = False):
        trend, seasonal = self.decomposition(x)

        h_trend = self.trend_encoder(trend)
        h_seasonal = self.seasonal_encoder(seasonal)

        combined = torch.cat([h_trend, h_seasonal], dim=-1)
        gate_weight = self.gate(combined)
        merged = self.merge(combined)
        hidden = self.norm(gate_weight * merged + (1 - gate_weight) * h_trend)

        if extract_hidden:
            return hidden  # (batch, hidden_size)
        return self.projection(hidden).squeeze(-1)


class TSGRUModel(Model):
    """
    Qlib-compatible TSGRU model.

    Wraps TSGRUNet to work with Qlib's DatasetH pipeline.
    Supports both standard prediction and hidden vector extraction for ensemble.
    """

    def __init__(
        self,
        d_feat: int = 6,
        hidden_size: int = 64,
        num_layers: int = 2,
        scales: str = "1,5,20",
        decomp_kernel: int = 25,
        dropout: float = 0.1,
        n_epochs: int = 100,
        lr: float = 1e-3,
        batch_size: int = 2048,
        early_stop: int = 10,
        loss: str = "mse",
        optimizer: str = "adam",
        GPU: int = -1,
        seed: int = 42,
        **kwargs,
    ):
        self.d_feat = d_feat
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.scales = [int(s) for s in str(scales).split(",")]
        self.decomp_kernel = decomp_kernel
        self.dropout = dropout
        self.n_epochs = n_epochs
        self.lr = lr
        self.batch_size = batch_size
        self.early_stop = early_stop
        self.loss_type = loss
        self.optimizer_type = optimizer
        self.seed = seed

        self.device = torch.device(
            f"cuda:{GPU}" if GPU >= 0 and torch.cuda.is_available() else "cpu"
        )
        self._build_model()

    def _build_model(self):
        torch.manual_seed(self.seed)
        self.model = TSGRUNet(
            d_feat=self.d_feat,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            scales=self.scales,
            decomp_kernel=self.decomp_kernel,
            dropout=self.dropout,
        ).to(self.device)

    def _reshape_features(self, features: np.ndarray) -> np.ndarray:
        """Reshape flat feature array into (n_samples, seq_len, d_feat)."""
        n_samples = len(features)
        n_feat = self.d_feat

        if features.shape[1] == n_feat:
            seq_len = max(self.scales) * 2 if max(self.scales) > 1 else 60
            X = features.reshape(n_samples, 1, n_feat)
            X = np.repeat(X, seq_len, axis=1)
        elif features.shape[1] % n_feat == 0:
            real_seq_len = features.shape[1] // n_feat
            X = features.reshape(n_samples, real_seq_len, n_feat)
        else:
            real_seq_len = features.shape[1] // n_feat
            trimmed = real_seq_len * n_feat
            X = features[:, :trimmed].reshape(n_samples, real_seq_len, n_feat)
        return X

    @staticmethod
    def _split_feature_label(df: pd.DataFrame):
        """Split DataFrame into feature and label parts, handling both MultiIndex and flat columns."""
        if isinstance(df.columns, pd.MultiIndex):
            feature_data = df["feature"]
            has_label = "label" in df.columns.get_level_values(0)
            label_data = df["label"] if has_label else pd.DataFrame(index=df.index)
        else:
            label_cols = [c for c in df.columns if c == "LABEL0" or str(c).lower().startswith("label")]
            feature_cols = [c for c in df.columns if c not in label_cols]
            feature_data = df[feature_cols]
            label_data = df[label_cols]
        return feature_data, label_data

    def _prepare_data(self, dataset: DatasetH, segment: str):
        df = dataset.prepare(
            segment,
            col_set=["feature", "label"],
            data_key="learn" if segment == "train" else "infer",
        )
        feature_data, label_data = self._split_feature_label(df)
        features = np.nan_to_num(feature_data.values, nan=0.0)

        if len(label_data.columns) > 0:
            labels = label_data.iloc[:, 0].values
            mask = ~np.isnan(labels)
            features, labels = features[mask], labels[mask]
        else:
            labels = None

        X = self._reshape_features(features)
        X_tensor = torch.FloatTensor(X)
        y_tensor = torch.FloatTensor(labels) if labels is not None else None
        return X_tensor, y_tensor

    def _prepare_data_with_index(self, dataset: DatasetH, segment: str):
        df = dataset.prepare(segment, col_set=["feature", "label"], data_key="infer")
        feature_data, _ = self._split_feature_label(df)
        features = np.nan_to_num(feature_data.values, nan=0.0)

        X = self._reshape_features(features)
        return torch.FloatTensor(X), df.index

    def fit(self, dataset: DatasetH):
        X_train, y_train = self._prepare_data(dataset, "train")
        X_valid, y_valid = self._prepare_data(dataset, "valid")

        if y_train is None or y_valid is None:
            raise ValueError(
                "标签数据为空，请检查 handler 配置中的 label 表达式是否正确，"
                "以及训练/验证时间段内是否有有效数据"
            )

        train_loader = DataLoader(
            TensorDataset(X_train, y_train),
            batch_size=self.batch_size, shuffle=True, drop_last=False,
        )

        criterion = nn.MSELoss()
        opt = (
            optim.Adam(self.model.parameters(), lr=self.lr)
            if self.optimizer_type == "adam"
            else optim.SGD(self.model.parameters(), lr=self.lr)
        )

        best_loss = float("inf")
        best_state = None
        patience_counter = 0

        for epoch in range(self.n_epochs):
            self.model.train()
            total_loss, n_batch = 0.0, 0

            for xb, yb in train_loader:
                xb, yb = xb.to(self.device), yb.to(self.device)
                opt.zero_grad()
                pred = self.model(xb)
                loss = criterion(pred, yb)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5.0)
                opt.step()
                total_loss += loss.item()
                n_batch += 1

            train_loss = total_loss / max(n_batch, 1)

            self.model.eval()
            with torch.no_grad():
                val_pred = self.model(X_valid.to(self.device))
                val_loss = criterion(val_pred, y_valid.to(self.device)).item()

            print(f"Epoch {epoch}: train_loss={train_loss:.6f} valid_loss={val_loss:.6f}")

            if val_loss < best_loss:
                best_loss = val_loss
                best_state = copy.deepcopy(self.model.state_dict())
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= self.early_stop:
                logger.info(f"Early stopping at epoch {epoch}")
                break

        if best_state is not None:
            self.model.load_state_dict(best_state)

    def predict(self, dataset: DatasetH, segment: str = "test") -> pd.Series:
        self.model.eval()
        X, index = self._prepare_data_with_index(dataset, segment)

        preds = []
        with torch.no_grad():
            for i in range(0, len(X), self.batch_size):
                xb = X[i:i + self.batch_size].to(self.device)
                pred = self.model(xb)
                preds.append(pred.cpu().numpy())

        return pd.Series(np.concatenate(preds), index=index)

    def extract_hidden_vectors(self, dataset: DatasetH, segment: str = "test") -> pd.DataFrame:
        """
        Extract hidden state vectors from the GRU encoder.
        Returns DataFrame (n_samples, hidden_size), indexed by (datetime, instrument).
        """
        self.model.eval()
        X, index = self._prepare_data_with_index(dataset, segment)

        hiddens = []
        with torch.no_grad():
            for i in range(0, len(X), self.batch_size):
                xb = X[i:i + self.batch_size].to(self.device)
                h = self.model(xb, extract_hidden=True)
                hiddens.append(h.cpu().numpy())

        hiddens = np.concatenate(hiddens)
        cols = [f"tsgru_h{i}" for i in range(hiddens.shape[1])]
        return pd.DataFrame(hiddens, index=index, columns=cols)
