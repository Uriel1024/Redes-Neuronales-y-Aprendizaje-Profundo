"""Módulo 3: Reconocedor de Patrones y Estimación de Volatilidad (Unidad III).

Incluye:
- Memoria Asociativa de Hopfield para patrones técnicos bipolares (8x8).
- Red de Función de Base Radial (RBF) para interpolación de superficie de volatilidad implícita.
- MLP Recurrente (RNN supervisado) como línea base recurrente de corto plazo.
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from alphapulse.core.base import AlphaPulseModule
from alphapulse.core.scalers import TemporalStandardScaler


def _series_to_bipolar_grid(values: np.ndarray, grid_size: int = 8) -> np.ndarray:
    """Discretiza una trayectoria de precios en una matriz bipolar {-1, +1}^{8x8}."""
    if len(values) < grid_size:
        pad = np.repeat(values[0], grid_size - len(values))
        seq = np.concatenate([pad, values])
    else:
        idx = np.linspace(0, len(values) - 1, grid_size).astype(int)
        seq = values[idx]

    v_min, v_max = float(np.min(seq)), float(np.max(seq))
    grid = np.full((grid_size, grid_size), -1.0, dtype=np.float64)
    if v_max - v_min < 1e-9:
        row = grid_size // 2
        grid[row, :] = 1.0
        return grid.reshape(-1)

    norm = (seq - v_min) / (v_max - v_min)
    for col, val in enumerate(norm):
        row = int(np.clip(round((1.0 - val) * (grid_size - 1)), 0, grid_size - 1))
        grid[row, col] = 1.0
    return grid.reshape(-1)


class HopfieldAssociativeMemory(AlphaPulseModule):
    """Memoria Asociativa de Hopfield sobre patrones técnicos en formato bipolar 8x8."""

    def __init__(self, grid_size: int = 8, max_iters: int = 20) -> None:
        super().__init__(name="Module3_Hopfield_Memory")
        self.grid_size = grid_size
        self.n_units = grid_size * grid_size
        self.max_iters = max_iters
        self.prototypes_: dict[str, np.ndarray] = {}
        self.W_: np.ndarray = np.zeros((self.n_units, self.n_units), dtype=np.float64)

    def _build_technical_prototypes(self) -> dict[str, np.ndarray]:
        templates = {
            "DOBLE_SUELO": np.array([1.0, 0.4, 0.05, 0.55, 0.08, 0.45, 0.85, 1.0]),
            "DOBLE_TECHO": np.array([0.0, 0.6, 0.95, 0.45, 0.92, 0.55, 0.15, 0.0]),
            "HOMBRO_CABEZA_HOMBRO": np.array([0.1, 0.65, 0.35, 1.0, 0.35, 0.65, 0.2, 0.05]),
            "VELA_DOJI": np.array([0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]),
        }
        return {name: _series_to_bipolar_grid(curve, self.grid_size) for name, curve in templates.items()}

    def fit(self, data: Any = None, **kwargs: Any) -> "HopfieldAssociativeMemory":
        """Almacena los prototipos mediante la regla hebbiana sin autoconexiones."""
        self.prototypes_ = self._build_technical_prototypes()
        W = np.zeros((self.n_units, self.n_units), dtype=np.float64)
        for vec in self.prototypes_.values():
            W += np.outer(vec, vec)
        W /= max(len(self.prototypes_), 1)
        np.fill_diagonal(W, 0.0)
        self.W_ = W
        self._is_fitted = True
        return self

    def energy(self, state: np.ndarray) -> float:
        return float(-0.5 * state @ self.W_ @ state)

    def predict(self, data: np.ndarray, **kwargs: Any) -> dict[str, Any]:
        """Recupera el patrón técnico más cercano minimizando la energía de Hopfield."""
        self._require_fitted()
        prices = np.asarray(data, dtype=np.float64).reshape(-1)
        window = prices[-min(len(prices), 24) :]
        state = _series_to_bipolar_grid(window, self.grid_size).copy()

        W = self.W_
        n_units = self.n_units
        for _ in range(self.max_iters):
            changed = False
            for idx in range(n_units):
                new_val = 1.0 if float(np.dot(W[idx], state)) >= 0.0 else -1.0
                if new_val != state[idx]:
                    state[idx] = new_val
                    changed = True
            if not changed:
                break

        best_name = "VELA_DOJI"
        best_sim = -2.0
        for name, proto in self.prototypes_.items():
            sim = float(np.dot(state, proto) / self.n_units)
            if sim > best_sim:
                best_sim = sim
                best_name = name

        e_val = self.energy(state) / self.n_units
        return {
            "pattern": best_name,
            "similarity": float(best_sim),
            "normalized_energy": float(e_val),
            "recovered_state": state,
        }

    def get_state(self) -> dict[str, Any]:
        return {
            "module": self.name,
            "fitted": self._is_fitted,
            "prototypes": list(self.prototypes_.keys()),
            "n_units": self.n_units,
        }


def _kmeans_numpy(X: np.ndarray, k: int, seed: int = 42, iters: int = 30) -> np.ndarray:
    """K-Means ligero en NumPy puro para inicializar centros de la red RBF."""
    rng = np.random.default_rng(seed)
    n = len(X)
    k = max(1, min(k, n))
    idx = rng.choice(n, size=k, replace=False)
    centers = X[idx].copy()
    for _ in range(iters):
        dists = np.sum((X[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        labels = np.argmin(dists, axis=1)
        new_centers = centers.copy()
        for c in range(k):
            mask = labels == c
            if np.any(mask):
                new_centers[c] = np.mean(X[mask], axis=0)
        if np.allclose(new_centers, centers, atol=1e-6):
            break
        centers = new_centers
    return centers


class RBFVolatilitySurface(AlphaPulseModule):
    """Red de Función de Base Radial (RBF) gaussiana para superficie de volatilidad."""

    def __init__(self, n_centers: int = 12, ridge_alpha: float = 1e-2, seed: int = 42) -> None:
        super().__init__(name="Module3_RBF_VolatilitySurface")
        self.n_centers = n_centers
        self.ridge_alpha = ridge_alpha
        self.seed = seed
        self.centers_: np.ndarray | None = None
        self.gamma_: float = 1.0
        self.weights_: np.ndarray | None = None
        self.bias_: float = 0.2
        self.input_mean_: np.ndarray = np.zeros(2, dtype=np.float64)
        self.input_std_: np.ndarray = np.ones(2, dtype=np.float64)
        self.source_mode_: str = "options_chain"
        self.train_rmse_: float = 0.0

    def _design_matrix(self, X_norm: np.ndarray) -> np.ndarray:
        assert self.centers_ is not None
        sq_dists = np.sum((X_norm[:, None, :] - self.centers_[None, :, :]) ** 2, axis=2)
        return np.exp(-self.gamma_ * sq_dists)

    @staticmethod
    def _fallback_surface_from_returns(log_returns: np.ndarray) -> pd.DataFrame:
        """Genera una superficie sintética calibrada con volatilidad realizada multi-horizonte."""
        rets = np.asarray(log_returns, dtype=np.float64)
        rets = rets[~np.isnan(rets)]
        base_vol = float(np.std(rets[-60:]) * np.sqrt(252)) if len(rets) >= 20 else 0.22
        base_vol = float(np.clip(base_vol, 0.08, 1.20))

        rows = []
        for m in np.linspace(0.85, 1.15, 9):
            for dte in (14.0, 30.0, 60.0, 90.0):
                skew = 0.45 * (m - 1.0) ** 2 - 0.05 * (m - 1.0)
                term = 0.02 * np.sqrt(30.0 / dte)
                rows.append({"moneyness": float(m), "dte": float(dte), "implied_vol": base_vol + skew + term})
        return pd.DataFrame(rows)

    def fit(self, data: pd.DataFrame | None, **kwargs: Any) -> "RBFVolatilitySurface":
        """Ajusta centros RBF vía K-Means y pesos vía regresión Ridge."""
        surface_df = pd.DataFrame()
        if data is not None and not data.empty:
            surface_df = data.dropna(subset=["moneyness", "dte", "implied_vol"]).copy()
            surface_df = surface_df[
                np.isfinite(surface_df["moneyness"])
                & np.isfinite(surface_df["dte"])
                & np.isfinite(surface_df["implied_vol"])
            ]

        if len(surface_df) < 4:
            log_returns = kwargs.get("fallback_returns", np.array([0.01, -0.01]))
            surface_df = self._fallback_surface_from_returns(log_returns)
            self.source_mode_ = "realized_vol_fallback"
        else:
            self.source_mode_ = "yfinance_options_chain"

        X_raw = np.stack(
            [
                surface_df["moneyness"].to_numpy(dtype=np.float64),
                np.log1p(np.maximum(surface_df["dte"].to_numpy(dtype=np.float64), 1.0)),
            ],
            axis=1,
        )
        y = surface_df["implied_vol"].to_numpy(dtype=np.float64)

        self.input_mean_ = np.mean(X_raw, axis=0)
        self.input_std_ = np.maximum(np.std(X_raw, axis=0), 1e-5)
        X_norm = (X_raw - self.input_mean_) / self.input_std_

        self.centers_ = _kmeans_numpy(X_norm, self.n_centers, seed=self.seed)
        if len(self.centers_) > 1:
            c_dists = np.sum((self.centers_[:, None, :] - self.centers_[None, :, :]) ** 2, axis=2)
            mean_d2 = float(np.mean(c_dists[c_dists > 0])) if np.any(c_dists > 0) else 1.0
            self.gamma_ = 1.0 / max(2.0 * mean_d2, 1e-3)
        else:
            self.gamma_ = 1.0

        Phi = self._design_matrix(X_norm)
        Phi_aug = np.column_stack([Phi, np.ones(len(Phi), dtype=np.float64)])
        reg = self.ridge_alpha * np.eye(Phi_aug.shape[1], dtype=np.float64)
        reg[-1, -1] = 0.0
        sol = np.linalg.solve(Phi_aug.T @ Phi_aug + reg, Phi_aug.T @ y)
        self.weights_ = sol[:-1]
        self.bias_ = float(sol[-1])

        y_hat = Phi @ self.weights_ + self.bias_
        self.train_rmse_ = float(np.sqrt(np.mean((y - y_hat) ** 2)))
        self._is_fitted = True
        return self

    def predict(self, data: np.ndarray | None = None, **kwargs: Any) -> dict[str, Any]:
        """Interpola la volatilidad implícita para pares (moneyness, dte)."""
        self._require_fitted()
        assert self.weights_ is not None

        if data is None:
            query = np.array([[1.0, 30.0]], dtype=np.float64)
        else:
            query = np.asarray(data, dtype=np.float64)
            if query.ndim == 1:
                query = query[None, :]

        X_raw = np.stack([query[:, 0], np.log1p(np.maximum(query[:, 1], 1.0))], axis=1)
        X_norm = (X_raw - self.input_mean_) / self.input_std_
        Phi = self._design_matrix(X_norm)
        iv = np.clip(Phi @ self.weights_ + self.bias_, 0.01, 3.0)
        return {
            "implied_vols": iv,
            "atm_30d_iv": float(iv[0]),
            "source_mode": self.source_mode_,
        }

    def get_state(self) -> dict[str, Any]:
        return {
            "module": self.name,
            "fitted": self._is_fitted,
            "n_centers": 0 if self.centers_ is None else len(self.centers_),
            "gamma": self.gamma_,
            "source_mode": self.source_mode_,
            "train_rmse": self.train_rmse_,
        }


class _SimpleRecurrentNet(nn.Module):
    """MLP Recurrente ligero (Elman RNN) para predicción de retorno a 1 paso."""

    def __init__(self, input_dim: int, hidden_dim: int = 32) -> None:
        super().__init__()
        self.rnn = nn.RNN(input_dim, hidden_dim, num_layers=1, batch_first=True, nonlinearity="tanh")
        self.head = nn.Sequential(nn.Dropout(0.15), nn.Linear(hidden_dim, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.rnn(x)
        return self.head(out[:, -1, :]).squeeze(-1)


class RecurrentMLPBaseline(AlphaPulseModule):
    """Línea base recurrente supervisada (Unidad III) sobre ventanas temporales."""

    def __init__(self, epochs: int = 12, lr: float = 1.5e-3, seed: int = 42, device: str = "cpu") -> None:
        super().__init__(name="Module3_Recurrent_MLP")
        self.epochs = epochs
        self.lr = lr
        self.seed = seed
        self.device = torch.device(device)
        if self.device.type == "cpu":
            target_threads = min(2, os.cpu_count() or 1)
            if torch.get_num_threads() > target_threads:
                torch.set_num_threads(target_threads)
        self.scaler = TemporalStandardScaler()
        self.model_: _SimpleRecurrentNet | None = None
        self.train_mse_: float = 0.0

    def fit(self, data: np.ndarray, **kwargs: Any) -> "RecurrentMLPBaseline":
        """Entrena sobre ventanas X (N, L, D) y retorno objetivo y_1d (N,)."""
        y = np.asarray(kwargs["targets_1d"], dtype=np.float32)
        X_scaled = self.scaler.fit_transform(data)

        torch.manual_seed(self.seed)
        self.model_ = _SimpleRecurrentNet(input_dim=X_scaled.shape[-1]).to(self.device)
        optimizer = torch.optim.AdamW(self.model_.parameters(), lr=self.lr, weight_decay=1e-3)
        criterion = nn.MSELoss()

        x_t = torch.tensor(X_scaled, dtype=torch.float32, device=self.device)
        y_t = torch.tensor(y, dtype=torch.float32, device=self.device)
        n_samples = len(x_t)
        batch_size = min(64, n_samples)

        self.model_.train()
        for _ in range(self.epochs):
            perm = torch.randperm(n_samples, device=self.device)
            for start in range(0, n_samples, batch_size):
                idx = perm[start : start + batch_size]
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(self.model_(x_t[idx]), y_t[idx])
                loss.backward()
                optimizer.step()

        self.model_.eval()
        with torch.no_grad():
            preds = self.model_(x_t).cpu().numpy()
        self.train_mse_ = float(np.mean((preds - y) ** 2))
        self._is_fitted = True
        return self

    def predict(self, data: np.ndarray, **kwargs: Any) -> np.ndarray:
        self._require_fitted()
        assert self.model_ is not None
        X_scaled = self.scaler.transform(data)
        self.model_.eval()
        with torch.no_grad():
            preds = self.model_(torch.tensor(X_scaled, dtype=torch.float32, device=self.device)).cpu().numpy()
        return preds

    def get_state(self) -> dict[str, Any]:
        return {
            "module": self.name,
            "fitted": self._is_fitted,
            "train_mse": self.train_mse_,
        }


class PatternsVolatilityModule(AlphaPulseModule):
    """Contenedor integrado del Módulo 3 (Hopfield + RBF + MLP Recurrente)."""

    def __init__(self, seed: int = 42, device: str = "cpu") -> None:
        super().__init__(name="Module3_Patterns_And_Volatility")
        self.hopfield = HopfieldAssociativeMemory()
        self.rbf = RBFVolatilitySurface(seed=seed)
        self.recurrent_mlp = RecurrentMLPBaseline(seed=seed, device=device)

    def fit(self, data: dict[str, Any], **kwargs: Any) -> "PatternsVolatilityModule":
        self.hopfield.fit(None)
        self.rbf.fit(
            data.get("options_surface"),
            fallback_returns=data.get("train_log_returns"),
        )
        self.recurrent_mlp.fit(
            data["X_windows"],
            targets_1d=data["y_1d_returns"],
        )
        self._is_fitted = True
        return self

    def predict(self, data: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        self._require_fitted()
        hop_out = self.hopfield.predict(data["close_prices"])
        rbf_out = self.rbf.predict(np.array([[1.0, 30.0]]))
        rnn_preds = self.recurrent_mlp.predict(data["X_windows"])
        return {
            "hopfield": hop_out,
            "rbf_atm_30d_iv": rbf_out["atm_30d_iv"],
            "rbf_source_mode": rbf_out["source_mode"],
            "rnn_pred_1d": rnn_preds,
            "latest_rnn_pred_1d": float(rnn_preds[-1]),
        }

    def get_state(self) -> dict[str, Any]:
        return {
            "module": self.name,
            "fitted": self._is_fitted,
            "hopfield": self.hopfield.get_state(),
            "rbf": self.rbf.get_state(),
            "recurrent_mlp": self.recurrent_mlp.get_state(),
        }

    def export_checkpoint(self) -> dict[str, Any]:
        self._require_fitted()
        assert self.recurrent_mlp.model_ is not None
        return {
            "hopfield": {
                "prototypes": {k: v.copy() for k, v in self.hopfield.prototypes_.items()},
                "W": self.hopfield.W_.copy(),
            },
            "rbf": {
                "centers": None if self.rbf.centers_ is None else self.rbf.centers_.copy(),
                "gamma": self.rbf.gamma_,
                "weights": None if self.rbf.weights_ is None else self.rbf.weights_.copy(),
                "bias": self.rbf.bias_,
                "input_mean": self.rbf.input_mean_.copy(),
                "input_std": self.rbf.input_std_.copy(),
                "source_mode": self.rbf.source_mode_,
                "train_rmse": self.rbf.train_rmse_,
            },
            "recurrent_mlp": {
                "scaler": self.recurrent_mlp.scaler.to_dict(),
                "train_mse": self.recurrent_mlp.train_mse_,
                "input_dim": int(self.recurrent_mlp.model_.rnn.input_size),
                "model_state": {k: v.detach().cpu() for k, v in self.recurrent_mlp.model_.state_dict().items()},
            },
        }

    def load_checkpoint(self, state: dict[str, Any]) -> "PatternsVolatilityModule":
        hop_s = state["hopfield"]
        self.hopfield.prototypes_ = {k: np.asarray(v, dtype=np.float64) for k, v in hop_s["prototypes"].items()}
        self.hopfield.W_ = np.asarray(hop_s["W"], dtype=np.float64)
        self.hopfield._is_fitted = True

        rbf_s = state["rbf"]
        self.rbf.centers_ = None if rbf_s["centers"] is None else np.asarray(rbf_s["centers"], dtype=np.float64)
        self.rbf.gamma_ = float(rbf_s["gamma"])
        self.rbf.weights_ = None if rbf_s["weights"] is None else np.asarray(rbf_s["weights"], dtype=np.float64)
        self.rbf.bias_ = float(rbf_s["bias"])
        self.rbf.input_mean_ = np.asarray(rbf_s["input_mean"], dtype=np.float64)
        self.rbf.input_std_ = np.asarray(rbf_s["input_std"], dtype=np.float64)
        self.rbf.source_mode_ = str(rbf_s["source_mode"])
        self.rbf.train_rmse_ = float(rbf_s["train_rmse"])
        self.rbf._is_fitted = True

        rnn_s = state["recurrent_mlp"]
        self.recurrent_mlp.scaler.load_dict(rnn_s["scaler"])
        self.recurrent_mlp.train_mse_ = float(rnn_s["train_mse"])
        self.recurrent_mlp.model_ = _SimpleRecurrentNet(input_dim=int(rnn_s["input_dim"])).to(
            self.recurrent_mlp.device
        )
        self.recurrent_mlp.model_.load_state_dict(rnn_s["model_state"])
        self.recurrent_mlp.model_.eval()
        self.recurrent_mlp._is_fitted = True

        self._is_fitted = True
        return self
