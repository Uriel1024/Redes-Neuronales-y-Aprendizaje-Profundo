"""Módulo 4: Detección No Supervisada de Regímenes y Portafolio (Unidad IV).

Incluye:
- Mapa Auto-Organizado de Kohonen (SOM 2D) para diversificación topológica de activos.
- Teoría de Resonancia Adaptativa (Fuzzy ART) para clasificación continua de regímenes.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from alphapulse.core.base import AlphaPulseModule


class KohonenSOM2D(AlphaPulseModule):
    """Mapa Auto-Organizado de Kohonen 2D sobre métricas financieras por activo."""

    def __init__(
        self,
        grid_shape: tuple[int, int] = (4, 4),
        epochs: int = 60,
        lr_init: float = 0.4,
        seed: int = 42,
    ) -> None:
        super().__init__(name="Module4_Kohonen_SOM_2D")
        self.grid_shape = grid_shape
        self.epochs = epochs
        self.lr_init = lr_init
        self.seed = seed
        self.weights_: np.ndarray | None = None
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.asset_coords_: dict[str, tuple[int, int]] = {}
        self.diversified_tickers_: list[str] = []

    @staticmethod
    def _compute_asset_metrics(universe_returns: pd.DataFrame) -> tuple[list[str], np.ndarray]:
        tickers = list(universe_returns.columns)
        mkt = universe_returns.mean(axis=1).to_numpy(dtype=np.float64)
        mkt_var = max(float(np.var(mkt)), 1e-8)

        rows = []
        for col in tickers:
            r = universe_returns[col].to_numpy(dtype=np.float64)
            ann_ret = float(np.mean(r) * 252.0)
            ann_vol = float(max(np.std(r) * np.sqrt(252.0), 1e-6))
            sharpe = ann_ret / ann_vol
            cum = np.exp(np.cumsum(r))
            peak = np.maximum.accumulate(cum)
            max_dd = float(np.min((cum - peak) / (peak + 1e-8)))
            beta = float(np.cov(r, mkt)[0, 1] / mkt_var) if len(r) > 2 else 1.0
            rows.append([ann_ret, ann_vol, sharpe, max_dd, beta])
        return tickers, np.asarray(rows, dtype=np.float64)

    def fit(self, data: pd.DataFrame, **kwargs: Any) -> "KohonenSOM2D":
        """Entrena el SOM 2D exclusivamente con retornos del universo de entrenamiento."""
        tickers, raw_metrics = self._compute_asset_metrics(data)
        self.mean_ = np.mean(raw_metrics, axis=0)
        self.std_ = np.maximum(np.std(raw_metrics, axis=0), 1e-6)
        X = (raw_metrics - self.mean_) / self.std_

        gx, gy = self.grid_shape
        dim = X.shape[1]
        rng = np.random.default_rng(self.seed)
        self.weights_ = rng.normal(0.0, 0.5, size=(gx, gy, dim))

        coords = np.stack(np.meshgrid(np.arange(gx), np.arange(gy), indexing="ij"), axis=-1)  # (gx, gy, 2)
        sigma_init = max(gx, gy) / 2.0

        for epoch in range(self.epochs):
            frac = epoch / max(self.epochs - 1, 1)
            lr = self.lr_init * np.exp(-2.0 * frac)
            sigma = max(sigma_init * np.exp(-2.5 * frac), 0.5)

            for x in X[rng.permutation(len(X))]:
                dists = np.sum((self.weights_ - x[None, None, :]) ** 2, axis=-1)
                bmu = np.unravel_index(int(np.argmin(dists)), (gx, gy))
                grid_d2 = np.sum((coords - np.array(bmu)[None, None, :]) ** 2, axis=-1)
                h = np.exp(-grid_d2 / (2.0 * sigma**2))[:, :, None]
                self.weights_ += lr * h * (x[None, None, :] - self.weights_)

        self.asset_coords_ = {}
        for ticker, x in zip(tickers, X):
            dists = np.sum((self.weights_ - x[None, None, :]) ** 2, axis=-1)
            bmu = np.unravel_index(int(np.argmin(dists)), (gx, gy))
            self.asset_coords_[ticker] = (int(bmu[0]), int(bmu[1]))

        self.diversified_tickers_ = self._select_diversified(
            tickers,
            max_assets=int(kwargs.get("portfolio_size", min(3, len(tickers)))),
            target_ticker=kwargs.get("target_ticker"),
        )
        self._is_fitted = True
        return self

    def _select_diversified(
        self,
        tickers: list[str],
        max_assets: int = 3,
        target_ticker: str | None = None,
    ) -> list[str]:
        if not tickers:
            return []
        selected = [target_ticker] if target_ticker in self.asset_coords_ else [tickers[0]]
        while len(selected) < min(max_assets, len(tickers)):
            best_t = None
            best_min_dist = -1.0
            for t in tickers:
                if t in selected:
                    continue
                c_t = np.array(self.asset_coords_[t], dtype=np.float64)
                min_d = min(
                    float(np.linalg.norm(c_t - np.array(self.asset_coords_[s], dtype=np.float64)))
                    for s in selected
                )
                if min_d > best_min_dist:
                    best_min_dist = min_d
                    best_t = t
            if best_t is None:
                break
            selected.append(best_t)
        return selected

    def predict(self, data: pd.DataFrame | None = None, **kwargs: Any) -> dict[str, Any]:
        self._require_fitted()
        if data is not None and not data.empty:
            assert self.weights_ is not None and self.mean_ is not None and self.std_ is not None
            tickers, raw_metrics = self._compute_asset_metrics(data)
            X = (raw_metrics - self.mean_) / self.std_
            gx, gy = self.grid_shape
            coords: dict[str, tuple[int, int]] = {}
            for ticker, x in zip(tickers, X):
                dists = np.sum((self.weights_ - x[None, None, :]) ** 2, axis=-1)
                bmu = np.unravel_index(int(np.argmin(dists)), (gx, gy))
                coords[ticker] = (int(bmu[0]), int(bmu[1]))
            return {"asset_coords": coords, "diversified_tickers": self.diversified_tickers_}
        return {"asset_coords": self.asset_coords_, "diversified_tickers": self.diversified_tickers_}

    def get_state(self) -> dict[str, Any]:
        return {
            "module": self.name,
            "fitted": self._is_fitted,
            "grid_shape": self.grid_shape,
            "asset_coords": self.asset_coords_,
            "diversified_tickers": self.diversified_tickers_,
        }


class FuzzyART(AlphaPulseModule):
    """Red Fuzzy ART para clasificación no supervisada de regímenes de mercado."""

    def __init__(
        self,
        vigilance: float = 0.72,
        alpha: float = 0.01,
        beta: float = 0.35,
        max_categories: int = 8,
    ) -> None:
        super().__init__(name="Module4_Fuzzy_ART")
        self.vigilance = vigilance
        self.alpha = alpha
        self.beta = beta
        self.max_categories = max_categories

        self.feat_min_: np.ndarray | None = None
        self.feat_max_: np.ndarray | None = None
        self.categories_: list[np.ndarray] = []

    @staticmethod
    def _complement_encode(x: np.ndarray) -> np.ndarray:
        x_clipped = np.clip(x, 0.0, 1.0)
        return np.concatenate([x_clipped, 1.0 - x_clipped], axis=-1)

    def _normalize(self, X: np.ndarray) -> np.ndarray:
        assert self.feat_min_ is not None and self.feat_max_ is not None
        span = np.maximum(self.feat_max_ - self.feat_min_, 1e-6)
        return np.clip((X - self.feat_min_) / span, 0.0, 1.0)

    def _assign_step(self, I_vec: np.ndarray, learn: bool = True) -> tuple[int, float]:
        if not self.categories_:
            if learn:
                self.categories_.append(I_vec.copy())
            return 0, 1.0

        norm_I = float(np.sum(I_vec))
        scores: list[tuple[float, int, float]] = []
        for idx, w in enumerate(self.categories_):
            fuzzy_and = np.minimum(I_vec, w)
            match = float(np.sum(fuzzy_and) / max(norm_I, 1e-8))
            choice = float(np.sum(fuzzy_and) / (self.alpha + float(np.sum(w))))
            scores.append((choice, idx, match))

        scores.sort(key=lambda item: item[0], reverse=True)
        for _, idx, match in scores:
            if match >= self.vigilance:
                if learn:
                    self.categories_[idx] = self.beta * np.minimum(I_vec, self.categories_[idx]) + (
                        1.0 - self.beta
                    ) * self.categories_[idx]
                return idx, match

        if learn and len(self.categories_) < self.max_categories:
            self.categories_.append(I_vec.copy())
            return len(self.categories_) - 1, 1.0

        # Si alcanzó el máximo de categorías, asigna al más cercano por match
        best_idx = max(scores, key=lambda item: item[2])[1]
        best_match = max(scores, key=lambda item: item[2])[2]
        return best_idx, best_match

    def fit(self, data: np.ndarray, **kwargs: Any) -> "FuzzyART":
        X = np.asarray(data, dtype=np.float64)
        self.feat_min_ = np.min(X, axis=0)
        self.feat_max_ = np.max(X, axis=0)
        self.categories_ = []

        X_norm = self._normalize(X)
        for row in X_norm:
            self._assign_step(self._complement_encode(row), learn=True)

        self._is_fitted = True
        return self

    def predict(self, data: np.ndarray, **kwargs: Any) -> dict[str, Any]:
        self._require_fitted()
        X = np.asarray(data, dtype=np.float64)
        if X.ndim == 1:
            X = X[None, :]
        X_norm = self._normalize(X)
        regimes: list[int] = []
        matches: list[float] = []
        allow_plasticity = bool(kwargs.get("allow_plasticity", False))
        for row in X_norm:
            r_id, m = self._assign_step(self._complement_encode(row), learn=allow_plasticity)
            regimes.append(r_id)
            matches.append(m)
        return {
            "regimes": np.asarray(regimes, dtype=np.int64),
            "matches": np.asarray(matches, dtype=np.float32),
            "latest_regime": int(regimes[-1]),
            "n_categories": len(self.categories_),
        }

    def get_state(self) -> dict[str, Any]:
        return {
            "module": self.name,
            "fitted": self._is_fitted,
            "vigilance": self.vigilance,
            "n_categories": len(self.categories_),
        }


class UnsupervisedRegimeModule(AlphaPulseModule):
    """Contenedor integrado del Módulo 4 (Kohonen SOM 2D + Fuzzy ART)."""

    REGIME_COLS = ["vol_20", "log_ret_20d", "hl_range", "vix_level", "rel_volume_20"]

    def __init__(self, seed: int = 42) -> None:
        super().__init__(name="Module4_Unsupervised_Regimes_Portfolio")
        self.som = KohonenSOM2D(seed=seed)
        self.fuzzy_art = FuzzyART()

    def _extract_regime_matrix(self, features_df: pd.DataFrame) -> np.ndarray:
        cols = [c for c in self.REGIME_COLS if c in features_df.columns]
        return features_df[cols].to_numpy(dtype=np.float64)

    def fit(self, data: dict[str, Any], **kwargs: Any) -> "UnsupervisedRegimeModule":
        self.som.fit(data["universe_returns"], target_ticker=data.get("target_ticker"))
        regime_mat = self._extract_regime_matrix(data["features_df"])
        self.fuzzy_art.fit(regime_mat)
        self._is_fitted = True
        return self

    def predict(self, data: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        self._require_fitted()
        som_out = self.som.predict(data.get("universe_returns"))
        art_out = self.fuzzy_art.predict(
            self._extract_regime_matrix(data["features_df"]),
            allow_plasticity=bool(kwargs.get("allow_plasticity", False)),
        )
        return {
            "diversified_tickers": som_out["diversified_tickers"],
            "asset_coords": som_out["asset_coords"],
            "regimes": art_out["regimes"],
            "latest_regime": art_out["latest_regime"],
            "n_regimes": art_out["n_categories"],
        }

    def get_state(self) -> dict[str, Any]:
        return {
            "module": self.name,
            "fitted": self._is_fitted,
            "som": self.som.get_state(),
            "fuzzy_art": self.fuzzy_art.get_state(),
        }

    def export_checkpoint(self) -> dict[str, Any]:
        self._require_fitted()
        return {
            "som": {
                "weights": None if self.som.weights_ is None else self.som.weights_.copy(),
                "mean": None if self.som.mean_ is None else self.som.mean_.copy(),
                "std": None if self.som.std_ is None else self.som.std_.copy(),
                "asset_coords": dict(self.som.asset_coords_),
                "diversified_tickers": list(self.som.diversified_tickers_),
            },
            "fuzzy_art": {
                "feat_min": None if self.fuzzy_art.feat_min_ is None else self.fuzzy_art.feat_min_.copy(),
                "feat_max": None if self.fuzzy_art.feat_max_ is None else self.fuzzy_art.feat_max_.copy(),
                "categories": [c.copy() for c in self.fuzzy_art.categories_],
            },
        }

    def load_checkpoint(self, state: dict[str, Any]) -> "UnsupervisedRegimeModule":
        som_s = state["som"]
        self.som.weights_ = None if som_s["weights"] is None else np.asarray(som_s["weights"], dtype=np.float64)
        self.som.mean_ = None if som_s["mean"] is None else np.asarray(som_s["mean"], dtype=np.float64)
        self.som.std_ = None if som_s["std"] is None else np.asarray(som_s["std"], dtype=np.float64)
        self.som.asset_coords_ = {str(k): tuple(v) for k, v in som_s["asset_coords"].items()}
        self.som.diversified_tickers_ = list(som_s["diversified_tickers"])
        self.som._is_fitted = True

        fa_s = state["fuzzy_art"]
        self.fuzzy_art.feat_min_ = None if fa_s["feat_min"] is None else np.asarray(fa_s["feat_min"], dtype=np.float64)
        self.fuzzy_art.feat_max_ = None if fa_s["feat_max"] is None else np.asarray(fa_s["feat_max"], dtype=np.float64)
        self.fuzzy_art.categories_ = [np.asarray(c, dtype=np.float64) for c in fa_s["categories"]]
        self.fuzzy_art._is_fitted = True

        self._is_fitted = True
        return self
