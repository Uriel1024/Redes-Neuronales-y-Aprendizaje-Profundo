"""Módulo 1: Motor Lógico de Salvaguarda (Unidad I — Modelo de McCulloch-Pitts)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from alphapulse.config import SafeguardConfig
from alphapulse.core.base import AlphaPulseModule


class SafeguardModule(AlphaPulseModule):
    """Circuito de detención automática determinista basado en neuronas de McCulloch-Pitts.

    Evalúa condiciones binarias excitatorias (dispersión intradía, liquidez relativa y
    varianza local acotada) y una entrada inhibitoria absoluta z_1 ante anomalías extremas
    o choques de volatilidad.

    Fórmula de disparo:
        y = Theta(sum_i w_i * x_i - theta) * (1 - z_1), con w_i = +1.
    """

    def __init__(self, config: SafeguardConfig | None = None) -> None:
        super().__init__(name="Module1_McCullochPitts_Safeguard")
        self.config = config or SafeguardConfig()
        self.weights = np.array([1.0, 1.0, 1.0], dtype=np.float64)
        self.baseline_vol60_: float = 0.02
        self.last_diagnostics_: dict[str, Any] = {}
        self.train_pass_rate_: float = 1.0

    def fit(self, data: pd.DataFrame, **kwargs: Any) -> "SafeguardModule":
        """Calibra referencias históricas de volatilidad exclusivamente sobre el train split."""
        if not isinstance(data, pd.DataFrame) or data.empty:
            raise ValueError("SafeguardModule.fit requiere un DataFrame no vacío de características.")

        if "vol_60" in data.columns:
            vol_series = data["vol_60"].replace([np.inf, -np.inf], np.nan).dropna()
            if not vol_series.empty:
                self.baseline_vol60_ = float(np.clip(vol_series.median(), 1e-4, 0.25))

        self._is_fitted = True
        train_eval = self.predict(data, news_items=kwargs.get("news_items"))
        self.train_pass_rate_ = float(np.mean(train_eval["passed_mask"]))
        return self

    def predict(self, data: pd.DataFrame, **kwargs: Any) -> dict[str, Any]:
        """Evalúa el estado del circuit breaker para cada fila del DataFrame."""
        self._require_fitted()
        if not isinstance(data, pd.DataFrame) or data.empty:
            raise ValueError("SafeguardModule.predict requiere un DataFrame no vacío.")

        hl_range = data.get("hl_range", pd.Series(0.0, index=data.index)).to_numpy(dtype=np.float64)
        rel_vol = data.get("rel_volume_20", pd.Series(1.0, index=data.index)).to_numpy(dtype=np.float64)
        vol_20 = data.get("vol_20", pd.Series(self.baseline_vol60_, index=data.index)).to_numpy(dtype=np.float64)
        vol_60 = data.get("vol_60", pd.Series(self.baseline_vol60_, index=data.index)).to_numpy(dtype=np.float64)
        log_ret_1d = data.get("log_ret_1d", pd.Series(0.0, index=data.index)).to_numpy(dtype=np.float64)
        vix_level = data.get("vix_level", pd.Series(0.20, index=data.index)).to_numpy(dtype=np.float64) * 100.0

        # Entradas excitatorias binarias x_1, x_2, x_3 in {0, 1}
        x1 = (hl_range <= self.config.max_intraday_spread_ratio).astype(np.float64)
        x2 = (rel_vol >= self.config.min_relative_volume).astype(np.float64)
        x3 = (vol_20 <= self.config.max_local_volatility).astype(np.float64)
        X_exc = np.stack([x1, x2, x3], axis=1)  # (T, 3)

        # Entrada inhibitoria absoluta z_1 in {0, 1}
        nan_mask = np.isnan(data.to_numpy(dtype=np.float64)).any(axis=1)
        ref_sigma = np.maximum(np.nan_to_num(vol_60, nan=self.baseline_vol60_), 1e-4)
        return_shock = np.abs(np.nan_to_num(log_ret_1d, nan=0.0)) > (
            self.config.shock_sigma_multiplier * ref_sigma
        )
        vix_shock = np.nan_to_num(vix_level, nan=20.0) > self.config.max_vix_level

        # Choque opcional por palabras críticas en noticias recientes (solo sobre el último paso)
        news_shock = np.zeros(len(data), dtype=bool)
        news_items = kwargs.get("news_items") or []
        if news_items:
            critical_terms = ("bankruptcy", "halt", "fraud", "delisting", "default", "sec investigation")
            combined_text = " ".join(
                f"{n.get('title', '')} {n.get('summary', '')}".lower() for n in news_items
            )
            if any(term in combined_text for term in critical_terms):
                news_shock[-1] = True

        z1 = (nan_mask | return_shock | vix_shock | news_shock).astype(np.float64)

        weighted_sum = X_exc @ self.weights
        heaviside = (weighted_sum >= float(self.config.threshold_theta)).astype(np.float64)
        y = heaviside * (1.0 - z1)

        latest_passed = bool(y[-1] >= 1.0)
        latest_inhibited = bool(z1[-1] >= 1.0)
        latest_score = float(weighted_sum[-1] / 3.0)

        self.last_diagnostics_ = {
            "latest_passed": latest_passed,
            "latest_inhibited": latest_inhibited,
            "latest_score": latest_score,
            "latest_excitatory": {
                "x1_spread_ok": bool(x1[-1]),
                "x2_liquidity_ok": bool(x2[-1]),
                "x3_variance_ok": bool(x3[-1]),
            },
            "latest_inhibitory_reasons": {
                "nan_detected": bool(nan_mask[-1]),
                "return_shock": bool(return_shock[-1]),
                "vix_shock": bool(vix_shock[-1]),
                "news_shock": bool(news_shock[-1]),
            },
        }

        return {
            "passed_mask": y.astype(bool),
            "inhibited_mask": z1.astype(bool),
            "excitatory_sum": weighted_sum,
            "latest_passed": latest_passed,
            "latest_inhibited": latest_inhibited,
            "latest_score": latest_score,
        }

    def get_state(self) -> dict[str, Any]:
        return {
            "module": self.name,
            "fitted": self._is_fitted,
            "weights": self.weights.tolist(),
            "theta": self.config.threshold_theta,
            "baseline_vol60": self.baseline_vol60_,
            "train_pass_rate": self.train_pass_rate_,
            "last_diagnostics": self.last_diagnostics_,
        }

    def export_checkpoint(self) -> dict[str, Any]:
        self._require_fitted()
        return {
            "weights": self.weights.copy(),
            "baseline_vol60": self.baseline_vol60_,
            "train_pass_rate": self.train_pass_rate_,
            "last_diagnostics": self.last_diagnostics_,
        }

    def load_checkpoint(self, state: dict[str, Any]) -> "SafeguardModule":
        self.weights = np.asarray(state["weights"], dtype=np.float64)
        self.baseline_vol60_ = float(state["baseline_vol60"])
        self.train_pass_rate_ = float(state["train_pass_rate"])
        self.last_diagnostics_ = dict(state.get("last_diagnostics", {}))
        self._is_fitted = True
        return self
