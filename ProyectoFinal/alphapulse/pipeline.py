"""Orquestador principal AlphaPulse Engine: ingesta yfinance, 5 módulos y pronóstico."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from alphapulse.config import (
    AlphaPulseConfig,
    DataConfig,
    SafeguardConfig,
    TransformerConfig,
    WalkForwardConfig,
)
from alphapulse.core.base import MarketBundle, PipelineDiagnostics
from alphapulse.data.features import FeatureDataset, build_feature_dataset
from alphapulse.data.yfinance_loader import YFinanceMarketLoader
from alphapulse.evaluation.walk_forward import WalkForwardValidator, build_auxiliary_context_matrix
from alphapulse.modules import (
    BaselineTrendModule,
    MultimodalTransformerModule,
    PatternsVolatilityModule,
    SafeguardModule,
    TreeStructuredSentimentEncoder,
    UnsupervisedRegimeModule,
)


class AlphaPulseEngine:
    """Plataforma modular jerárquica AlphaPulse Engine (Módulos 1–5)."""

    def __init__(self, config: AlphaPulseConfig | None = None) -> None:
        self.config = config or AlphaPulseConfig()
        self.module1 = SafeguardModule(self.config.safeguard)
        self.module2 = BaselineTrendModule(seed=self.config.seed)
        self.module3 = PatternsVolatilityModule(seed=self.config.seed)
        self.module4 = UnsupervisedRegimeModule(seed=self.config.seed)
        self.module5 = MultimodalTransformerModule(
            config=self.config.transformer,
            seed=self.config.seed,
            device=self.config.device,
        )
        self.sentiment_encoder = TreeStructuredSentimentEncoder()
        self._dataset: FeatureDataset | None = None
        self._bundle: MarketBundle | None = None

    def load_market_data(self) -> MarketBundle:
        return YFinanceMarketLoader(self.config.data).load()

    def prepare_dataset(self, bundle: MarketBundle) -> FeatureDataset:
        return build_feature_dataset(
            bundle,
            lookback_window=self.config.data.lookback_window,
            forecast_horizon=self.config.data.forecast_horizon,
        )

    def fit(self, bundle: MarketBundle) -> "AlphaPulseEngine":
        """Entrena jerárquicamente los 5 módulos sobre el histórico disponible."""
        dataset = self.prepare_dataset(bundle)
        self._bundle = bundle
        self._dataset = dataset

        # Módulos 1–4
        self.module1.fit(dataset.features_df, news_items=bundle.news_items)
        self.module2.fit(dataset.features_df)
        self.module3.fit(
            {
                "options_surface": bundle.options_surface,
                "train_log_returns": dataset.log_returns,
                "X_windows": dataset.X_windows,
                "y_1d_returns": dataset.y_cum_log_returns[:, 0],
            }
        )
        self.module4.fit(
            {
                "universe_returns": dataset.universe_returns,
                "features_df": dataset.features_df,
                "target_ticker": bundle.target_ticker,
            }
        )

        # Contexto auxiliar para Módulo 5
        m2_out = self.module2.predict(dataset.features_df)
        m4_out = self.module4.predict(
            {"universe_returns": dataset.universe_returns, "features_df": dataset.features_df}
        )
        sentiment_score = self.sentiment_encoder.score_news(bundle.news_items)

        close_series = pd.Series(dataset.close_prices, index=dataset.dates)
        X_aux = build_auxiliary_context_matrix(
            sample_dates=dataset.sample_dates,
            features_df=dataset.features_df,
            close_series=close_series,
            baseline_out=m2_out,
            patterns_mod=self.module3,
            unsup_out=m4_out,
            sentiment_score=sentiment_score,
        )
        X_univ = dataset.universe_returns.loc[dataset.sample_dates].to_numpy(dtype=np.float32)

        self.module5.fit(
            {
                "X_windows": dataset.X_windows,
                "X_universe": X_univ,
                "X_aux": X_aux,
                "y_cum_log_returns": dataset.y_cum_log_returns,
            }
        )
        return self

    def predict_future(self, bundle: MarketBundle | None = None) -> tuple[PipelineDiagnostics, pd.DataFrame]:
        """Genera el pronóstico futuro (t+1..t+H) y diagnósticos de los 5 módulos."""
        target_bundle = bundle or self._bundle
        if target_bundle is None:
            raise RuntimeError("Se requiere un MarketBundle o llamar primero a .fit(bundle).")

        dataset = self.prepare_dataset(target_bundle)
        self._bundle = target_bundle
        self._dataset = dataset

        m1_out = self.module1.predict(dataset.features_df, news_items=target_bundle.news_items)
        m2_out = self.module2.predict(dataset.features_df)
        m3_out = self.module3.predict(
            {
                "close_prices": dataset.close_prices,
                "X_windows": dataset.latest_window,
            }
        )
        m4_out = self.module4.predict(
            {
                "universe_returns": dataset.universe_returns,
                "features_df": dataset.features_df,
            }
        )
        sentiment_score = self.sentiment_encoder.score_news(target_bundle.news_items)
        n_reg = max(int(m4_out.get("n_regimes", 1)), 1)

        latest_aux = np.array(
            [
                [
                    float(m2_out["latest_mlp_prob"]),
                    float(m3_out["hopfield"]["similarity"]),
                    float(m3_out["rbf_atm_30d_iv"]),
                    float(m4_out["latest_regime"] / max(n_reg - 1, 1)),
                    float(sentiment_score),
                ]
            ],
            dtype=np.float32,
        )
        latest_univ = dataset.universe_returns.iloc[[-1]].to_numpy(dtype=np.float32)

        m5_out = self.module5.predict(
            {
                "X_windows": dataset.latest_window,
                "X_universe": latest_univ,
                "X_aux": latest_aux,
                "base_close": np.array([dataset.latest_close], dtype=np.float64),
            }
        )

        pred_ret_q = m5_out["predicted_returns_q"][0]  # (H, Q)
        pred_price_q = m5_out["predicted_prices_q"][0]  # (H, Q)

        diagnostics = PipelineDiagnostics(
            safeguard_passed=bool(m1_out["latest_passed"]),
            safeguard_score=float(m1_out["latest_score"]),
            inhibited=bool(m1_out["latest_inhibited"]),
            baseline_direction_prob=float(m2_out["latest_mlp_prob"]),
            hopfield_pattern=str(m3_out["hopfield"]["pattern"]),
            hopfield_energy=float(m3_out["hopfield"]["normalized_energy"]),
            rbf_implied_vol=float(m3_out["rbf_atm_30d_iv"]),
            som_diversified_tickers=list(m4_out["diversified_tickers"]),
            fuzzy_art_regime=int(m4_out["latest_regime"]),
            systemic_risk_mse=float(m5_out["latest_systemic_risk_mse"]),
            sentiment_score=float(sentiment_score),
            last_close=float(dataset.latest_close),
            predicted_returns_q=pred_ret_q,
            predicted_prices_q=pred_price_q,
        )

        future_dates = pd.bdate_range(
            start=dataset.latest_date + pd.Timedelta(days=1),
            periods=self.config.data.forecast_horizon,
        )
        forecast_df = pd.DataFrame(
            {
                "date": future_dates,
                "horizon_day": np.arange(1, self.config.data.forecast_horizon + 1),
                "price_q10": pred_price_q[:, 0],
                "price_q50": pred_price_q[:, 1],
                "price_q90": pred_price_q[:, 2],
                "cum_return_q50_pct": (np.exp(pred_ret_q[:, 1]) - 1.0) * 100.0,
            }
        )
        return diagnostics, forecast_df

    def run_walk_forward(self, bundle: MarketBundle) -> dict[str, Any]:
        dataset = self.prepare_dataset(bundle)
        return WalkForwardValidator(self.config).run(bundle, dataset)

    def get_system_state(self) -> dict[str, Any]:
        return {
            "module1": self.module1.get_state(),
            "module2": self.module2.get_state(),
            "module3": self.module3.get_state(),
            "module4": self.module4.get_state(),
            "module5": self.module5.get_state(),
        }

    def save_checkpoint(
        self,
        path: str | Path,
        metadata: dict[str, Any] | None = None,
    ) -> Path:
        """Guarda los pesos y estado de los 5 módulos entrenados en disco."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "metadata": dict(metadata or {}),
            "config": asdict(self.config),
            "module1": self.module1.export_checkpoint(),
            "module2": self.module2.export_checkpoint(),
            "module3": self.module3.export_checkpoint(),
            "module4": self.module4.export_checkpoint(),
            "module5": self.module5.export_checkpoint(),
        }
        torch.save(payload, out_path)
        return out_path

    @classmethod
    def load_checkpoint(
        cls,
        path: str | Path,
        device: str | None = None,
    ) -> tuple["AlphaPulseEngine", dict[str, Any]]:
        """Reconstruye un AlphaPulseEngine entrenado desde un checkpoint guardado."""
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
        cfg_dict = payload["config"]
        cfg = AlphaPulseConfig(
            seed=int(cfg_dict.get("seed", 42)),
            device=device or str(cfg_dict.get("device", "auto")),
            data=DataConfig(**cfg_dict["data"]),
            safeguard=SafeguardConfig(**cfg_dict["safeguard"]),
            transformer=TransformerConfig(**cfg_dict["transformer"]),
            walk_forward=WalkForwardConfig(**cfg_dict["walk_forward"]),
        )
        engine = cls(cfg)
        engine.module1.load_checkpoint(payload["module1"])
        engine.module2.load_checkpoint(payload["module2"])
        engine.module3.load_checkpoint(payload["module3"])
        engine.module4.load_checkpoint(payload["module4"])
        engine.module5.load_checkpoint(payload["module5"])
        return engine, dict(payload.get("metadata", {}))
