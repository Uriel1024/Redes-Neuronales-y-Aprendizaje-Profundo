"""Contratos base e interfaces homogéneas de AlphaPulse Engine."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np


class AlphaPulseModule(ABC):
    """Interfaz homogénea (fit, predict, get_state) exigida por la propuesta.

    Todos los módulos analíticos del sistema implementan este contrato para
    garantizar desacoplamiento, auditoría y sustitución aislada.
    """

    def __init__(self, name: str) -> None:
        self.name = name
        self._is_fitted: bool = False

    @abstractmethod
    def fit(self, data: Any, **kwargs: Any) -> "AlphaPulseModule":
        """Entrena o calibra el módulo exclusivamente con datos históricos de entrenamiento."""

    @abstractmethod
    def predict(self, data: Any, **kwargs: Any) -> Any:
        """Ejecuta inferencia causal sobre nuevos datos."""

    @abstractmethod
    def get_state(self) -> dict[str, Any]:
        """Retorna el estado interno serializable y métricas de diagnóstico del módulo."""

    def _require_fitted(self) -> None:
        if not self._is_fitted:
            raise RuntimeError(f"El módulo '{self.name}' debe entrenarse con .fit() antes de predecir.")


@dataclass
class MarketBundle:
    """Contenedor unificado de datos obtenidos desde yfinance."""

    target_ticker: str
    ohlcv_target: Any  # pd.DataFrame
    close_universe: Any  # pd.DataFrame (fechas x tickers)
    macro_data: Any  # pd.DataFrame (^VIX, ^GSPC, etc.)
    options_surface: Any = None  # pd.DataFrame opcional con strike, dte, impliedVolatility
    news_items: list[dict[str, Any]] = field(default_factory=list)
    source: str = "yfinance"


@dataclass
class PipelineDiagnostics:
    """Estado consolidado de una corrida de inferencia en AlphaPulse Engine."""

    safeguard_passed: bool
    safeguard_score: float
    inhibited: bool
    baseline_direction_prob: float
    hopfield_pattern: str
    hopfield_energy: float
    rbf_implied_vol: float
    som_diversified_tickers: list[str]
    fuzzy_art_regime: int
    systemic_risk_mse: float
    sentiment_score: float
    last_close: float
    predicted_returns_q: np.ndarray  # (H, Q)
    predicted_prices_q: np.ndarray  # (H, Q)
