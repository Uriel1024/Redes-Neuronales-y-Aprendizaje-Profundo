"""Módulo 2: Clasificación de Tendencia y Línea Base (Unidad II — Perceptrón Simple y MLP)."""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from alphapulse.core.base import AlphaPulseModule
from alphapulse.core.scalers import TemporalStandardScaler


def _binary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_t = y_true.astype(int)
    y_p = y_pred.astype(int)
    acc = float(np.mean(y_t == y_p)) if len(y_t) else 0.0
    tp = int(np.sum((y_t == 1) & (y_p == 1)))
    fp = int(np.sum((y_t == 0) & (y_p == 1)))
    fn = int(np.sum((y_t == 1) & (y_p == 0)))
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {"accuracy": acc, "f1": float(f1)}


class _TabularTrendMLP(nn.Module):
    """Perceptrón Multicapa no lineal para clasificación binaria de tendencia."""

    def __init__(self, in_features: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(16, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class BaselineTrendModule(AlphaPulseModule):
    """Contrasta un Perceptrón Simple lineal contra un Perceptrón Multicapa (MLP)."""

    def __init__(
        self,
        epochs: int = 20,
        lr: float = 1e-3,
        seed: int = 42,
        device: str = "cpu",
    ) -> None:
        super().__init__(name="Module2_Perceptron_And_MLP_Baseline")
        self.epochs = epochs
        self.lr = lr
        self.seed = seed
        self.device = torch.device(device)
        if self.device.type == "cpu":
            target_threads = min(2, os.cpu_count() or 1)
            if torch.get_num_threads() > target_threads:
                torch.set_num_threads(target_threads)

        self.perc_scaler = TemporalStandardScaler()
        self.mlp_scaler = TemporalStandardScaler()
        self.perc_weights_: np.ndarray = np.zeros(2, dtype=np.float64)
        self.perc_bias_: float = 0.0
        self.mlp_: _TabularTrendMLP | None = None
        self.feature_cols_: list[str] = []
        self.train_metrics_: dict[str, Any] = {}

    @staticmethod
    def _extract_perceptron_features(df: pd.DataFrame) -> np.ndarray:
        ret = df.get("log_ret_1d", pd.Series(0.0, index=df.index)).to_numpy(dtype=np.float32)
        vol_chg = df.get("log_vol_change", pd.Series(0.0, index=df.index)).to_numpy(dtype=np.float32)
        return np.stack([ret, vol_chg], axis=1)

    def fit(self, data: pd.DataFrame, **kwargs: Any) -> "BaselineTrendModule":
        """Entrena Perceptrón Simple y MLP sobre pares (X_t -> y_{t+1} = 1[r_{t+1} > 0])."""
        if not isinstance(data, pd.DataFrame) or len(data) < 20:
            raise ValueError("BaselineTrendModule.fit requiere al menos 20 filas de características.")

        next_returns = kwargs.get("next_returns")
        if next_returns is None:
            # r_{t+1} tomado de log_ret_1d desplazado -1
            next_returns = data["log_ret_1d"].shift(-1).to_numpy(dtype=np.float64)
            valid = ~np.isnan(next_returns)
            df_train = data.iloc[valid].copy()
            y_bin = (next_returns[valid] > 0.0).astype(np.float32)
        else:
            df_train = data.copy()
            y_bin = (np.asarray(next_returns, dtype=np.float64) > 0.0).astype(np.float32)

        self.feature_cols_ = list(df_train.columns)

        # 1) Perceptrón Simple (Rosenblatt) sobre [retorno rezagado, cambio relativo de volumen]
        X_perc_raw = self._extract_perceptron_features(df_train)
        X_perc = self.perc_scaler.fit_transform(X_perc_raw).astype(np.float64)
        y_signed = np.where(y_bin > 0.5, 1.0, -1.0)

        rng = np.random.default_rng(self.seed)
        w0, w1 = (float(v) for v in rng.normal(0.0, 0.01, size=X_perc.shape[1]))
        b = 0.0
        eta = 0.01
        best_w = np.array([w0, w1], dtype=np.float64)
        best_b, best_acc = b, -1.0
        perc_errors: list[int] = []
        x0_list = X_perc[:, 0].tolist()
        x1_list = X_perc[:, 1].tolist()
        ys_list = y_signed.tolist()
        n_perc = max(len(ys_list), 1)

        for _ in range(20):
            errors = 0
            for xi0, xi1, yi in zip(x0_list, x1_list, ys_list):
                pred = 1.0 if (w0 * xi0 + w1 * xi1 + b) >= 0.0 else -1.0
                if pred != yi:
                    step = eta * yi
                    w0 += step * xi0
                    w1 += step * xi1
                    b += step
                    errors += 1
            perc_errors.append(errors)
            acc_epoch = 1.0 - errors / n_perc
            if acc_epoch > best_acc:
                best_acc = acc_epoch
                best_w = np.array([w0, w1], dtype=np.float64)
                best_b = float(b)

        self.perc_weights_ = best_w
        self.perc_bias_ = best_b
        perc_pred_train = ((X_perc @ self.perc_weights_ + self.perc_bias_) >= 0.0).astype(int)
        perc_metrics = _binary_metrics(y_bin, perc_pred_train)

        # 2) Perceptrón Multicapa (MLP) en PyTorch sobre todas las características
        torch.manual_seed(self.seed)
        X_mlp = self.mlp_scaler.fit_transform(df_train[self.feature_cols_].to_numpy(dtype=np.float32))
        self.mlp_ = _TabularTrendMLP(in_features=X_mlp.shape[1]).to(self.device)
        optimizer = torch.optim.AdamW(self.mlp_.parameters(), lr=self.lr, weight_decay=1e-3)
        criterion = nn.BCEWithLogitsLoss()

        x_tensor = torch.tensor(X_mlp, dtype=torch.float32, device=self.device)
        y_tensor = torch.tensor(y_bin, dtype=torch.float32, device=self.device)

        n_samples = len(x_tensor)
        batch_size = min(64, n_samples)

        self.mlp_.train()
        loss_history: list[float] = []
        for _ in range(self.epochs):
            epoch_loss = 0.0
            n_batches = 0
            perm = torch.randperm(n_samples, device=self.device)
            for start in range(0, n_samples, batch_size):
                idx = perm[start : start + batch_size]
                if len(idx) < 2:
                    continue
                optimizer.zero_grad(set_to_none=True)
                logits = self.mlp_(x_tensor[idx])
                loss = criterion(logits, y_tensor[idx])
                loss.backward()
                optimizer.step()
                epoch_loss += float(loss.item())
                n_batches += 1
            loss_history.append(epoch_loss / max(n_batches, 1))

        self.mlp_.eval()
        with torch.no_grad():
            probs_train = torch.sigmoid(self.mlp_(x_tensor)).cpu().numpy()
        mlp_pred_train = (probs_train >= 0.5).astype(int)
        mlp_metrics = _binary_metrics(y_bin, mlp_pred_train)

        self.train_metrics_ = {
            "perceptron_train_acc": perc_metrics["accuracy"],
            "perceptron_train_f1": perc_metrics["f1"],
            "perceptron_final_errors": perc_errors[-1] if perc_errors else 0,
            "mlp_train_acc": mlp_metrics["accuracy"],
            "mlp_train_f1": mlp_metrics["f1"],
            "mlp_final_loss": loss_history[-1] if loss_history else 0.0,
        }
        self._is_fitted = True
        return self

    def predict(self, data: pd.DataFrame, **kwargs: Any) -> dict[str, Any]:
        """Predice dirección de tendencia t -> t+1 con Perceptrón Simple y MLP."""
        self._require_fitted()
        assert self.mlp_ is not None

        X_perc = self.perc_scaler.transform(self._extract_perceptron_features(data)).astype(np.float64)
        perc_logits = X_perc @ self.perc_weights_ + self.perc_bias_
        perc_pred = (perc_logits >= 0.0).astype(int)

        X_mlp = self.mlp_scaler.transform(data[self.feature_cols_].to_numpy(dtype=np.float32))
        x_tensor = torch.tensor(X_mlp, dtype=torch.float32, device=self.device)
        self.mlp_.eval()
        with torch.no_grad():
            mlp_probs = torch.sigmoid(self.mlp_(x_tensor)).cpu().numpy()
        mlp_pred = (mlp_probs >= 0.5).astype(int)

        return {
            "perceptron_pred": perc_pred,
            "mlp_prob": mlp_probs,
            "mlp_pred": mlp_pred,
            "latest_mlp_prob": float(mlp_probs[-1]),
            "latest_perceptron_pred": int(perc_pred[-1]),
        }

    def get_state(self) -> dict[str, Any]:
        return {
            "module": self.name,
            "fitted": self._is_fitted,
            "perceptron_weights": self.perc_weights_.tolist(),
            "perceptron_bias": self.perc_bias_,
            "train_metrics": self.train_metrics_,
        }

    def export_checkpoint(self) -> dict[str, Any]:
        self._require_fitted()
        assert self.mlp_ is not None
        return {
            "perc_scaler": self.perc_scaler.to_dict(),
            "mlp_scaler": self.mlp_scaler.to_dict(),
            "perc_weights": self.perc_weights_.copy(),
            "perc_bias": self.perc_bias_,
            "feature_cols": list(self.feature_cols_),
            "train_metrics": dict(self.train_metrics_),
            "mlp_state": {k: v.detach().cpu() for k, v in self.mlp_.state_dict().items()},
        }

    def load_checkpoint(self, state: dict[str, Any]) -> "BaselineTrendModule":
        self.perc_scaler.load_dict(state["perc_scaler"])
        self.mlp_scaler.load_dict(state["mlp_scaler"])
        self.perc_weights_ = np.asarray(state["perc_weights"], dtype=np.float64)
        self.perc_bias_ = float(state["perc_bias"])
        self.feature_cols_ = list(state["feature_cols"])
        self.train_metrics_ = dict(state["train_metrics"])
        self.mlp_ = _TabularTrendMLP(in_features=len(self.feature_cols_)).to(self.device)
        self.mlp_.load_state_dict(state["mlp_state"])
        self.mlp_.eval()
        self._is_fitted = True
        return self
