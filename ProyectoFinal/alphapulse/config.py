"""Configuración tipada central para AlphaPulse Engine."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class DataConfig:
    """Parámetros de ingesta de mercado vía yfinance e ingeniería de características."""

    target_ticker: str = "AAPL"
    universe_tickers: list[str] = field(
        default_factory=lambda: ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "SPY"]
    )
    macro_tickers: list[str] = field(default_factory=lambda: ["^VIX", "^GSPC"])
    period: str = "3y"
    interval: str = "1d"
    lookback_window: int = 32
    forecast_horizon: int = 5
    fetch_options: bool = True
    fetch_news: bool = True


@dataclass
class SafeguardConfig:
    """Parámetros del Módulo 1 (Motor Lógico de Salvaguarda McCulloch-Pitts)."""

    max_intraday_spread_ratio: float = 0.08
    min_relative_volume: float = 0.25
    max_local_volatility: float = 0.06
    shock_sigma_multiplier: float = 4.5
    max_vix_level: float = 45.0
    threshold_theta: int = 2


@dataclass
class TransformerConfig:
    """Hiperparámetros del Módulo 5 (Transformer Multi-Horizonte y ramas multimodales)."""

    d_model: int = 32
    nhead: int = 4
    num_encoder_layers: int = 2
    dim_feedforward: int = 64
    dropout: float = 0.2
    ae_latent_dim: int = 8
    gaf_size: int = 16
    gaf_latent_dim: int = 12
    quantiles: tuple[float, ...] = (0.1, 0.5, 0.9)
    huber_weight: float = 0.5
    learning_rate: float = 1.5e-3
    weight_decay: float = 1e-3
    epochs: int = 15
    batch_size: int = 64
    patience: int = 5
    grad_clip_norm: float = 1.0


@dataclass
class WalkForwardConfig:
    """Parámetros de validación cronológica estricta (walk-forward validation)."""

    min_train_size: int = 250
    val_size: int = 50
    test_size: int = 60
    step_size: int = 120
    expanding: bool = True
    transaction_cost_bps: float = 5.0


@dataclass
class AlphaPulseConfig:
    """Configuración global unificada de AlphaPulse Engine."""

    seed: int = 42
    device: str = "auto"
    data: DataConfig = field(default_factory=DataConfig)
    safeguard: SafeguardConfig = field(default_factory=SafeguardConfig)
    transformer: TransformerConfig = field(default_factory=TransformerConfig)
    walk_forward: WalkForwardConfig = field(default_factory=WalkForwardConfig)
