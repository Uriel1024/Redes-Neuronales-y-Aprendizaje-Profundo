"""Pruebas unitarias y de integración para AlphaPulse Engine."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from alphapulse.cache import load_or_fit_engine
from alphapulse.config import AlphaPulseConfig
from alphapulse.data.features import build_feature_dataset
from alphapulse.data.yfinance_loader import generate_synthetic_market_bundle
from alphapulse.evaluation.walk_forward import WalkForwardValidator
from alphapulse.modules import (
    BaselineTrendModule,
    FuzzyART,
    HopfieldAssociativeMemory,
    KohonenSOM2D,
    PatternsVolatilityModule,
    RBFVolatilitySurface,
    SafeguardModule,
    TreeStructuredSentimentEncoder,
    UnsupervisedRegimeModule,
)
from alphapulse.modules.transformer_core import compute_gasf_tensor
from alphapulse.pipeline import AlphaPulseEngine


def test_module1_mcculloch_pitts_inhibition_and_threshold() -> None:
    dates = pd.bdate_range("2025-01-01", periods=30)
    df = pd.DataFrame(
        {
            "hl_range": np.full(30, 0.01),
            "rel_volume_20": np.full(30, 1.1),
            "vol_20": np.full(30, 0.015),
            "vol_60": np.full(30, 0.015),
            "log_ret_1d": np.full(30, 0.002),
            "vix_level": np.full(30, 0.18),
        },
        index=dates,
    )
    mod = SafeguardModule().fit(df)
    res_ok = mod.predict(df)
    assert res_ok["latest_passed"] is True
    assert res_ok["latest_inhibited"] is False

    # Activar inhibición absoluta z_1 por choque extremo de retorno
    df_shock = df.copy()
    df_shock.iloc[-1, df_shock.columns.get_loc("log_ret_1d")] = -0.25
    res_shock = mod.predict(df_shock)
    assert res_shock["latest_inhibited"] is True
    assert res_shock["latest_passed"] is False

    # Activar inhibición absoluta por noticia crítica
    res_news = mod.predict(df, news_items=[{"title": "Company files for bankruptcy", "summary": ""}])
    assert res_news["latest_inhibited"] is True
    assert res_news["latest_passed"] is False


def test_module2_perceptron_and_mlp_interface() -> None:
    bundle = generate_synthetic_market_bundle(n_days=220, seed=7)
    ds = build_feature_dataset(bundle, lookback_window=20, forecast_horizon=3)
    mod = BaselineTrendModule(epochs=8, seed=7).fit(ds.features_df)
    out = mod.predict(ds.features_df)
    assert len(out["mlp_prob"]) == len(ds.features_df)
    assert 0.0 <= out["latest_mlp_prob"] <= 1.0
    state = mod.get_state()
    assert state["fitted"] is True
    assert "mlp_train_acc" in state["train_metrics"]


def test_module3_hopfield_rbf_and_fallback() -> None:
    hop = HopfieldAssociativeMemory().fit()
    w_curve = np.array([100, 95, 90, 96, 91, 96, 102, 105], dtype=np.float64)
    hop_out = hop.predict(w_curve)
    assert hop_out["pattern"] in {"DOBLE_SUELO", "DOBLE_TECHO", "HOMBRO_CABEZA_HOMBRO", "VELA_DOJI"}
    assert len(hop_out["recovered_state"]) == 64

    rbf_fallback = RBFVolatilitySurface().fit(None, fallback_returns=np.random.normal(0, 0.015, 100))
    pred_iv = rbf_fallback.predict(np.array([[1.0, 30.0]]))
    assert pred_iv["source_mode"] == "realized_vol_fallback"
    assert 0.01 <= pred_iv["atm_30d_iv"] <= 3.0


def test_module4_som_and_fuzzy_art() -> None:
    bundle = generate_synthetic_market_bundle(n_days=240, seed=11)
    ds = build_feature_dataset(bundle, lookback_window=20, forecast_horizon=3)
    mod4 = UnsupervisedRegimeModule(seed=11).fit(
        {"universe_returns": ds.universe_returns, "features_df": ds.features_df, "target_ticker": "AAPL"}
    )
    out = mod4.predict({"universe_returns": ds.universe_returns, "features_df": ds.features_df})
    assert "AAPL" in out["diversified_tickers"]
    assert len(out["diversified_tickers"]) == 3
    assert out["n_regimes"] >= 1


def test_module5_gasf_and_recursive_sentiment() -> None:
    seq = torch.linspace(-1.0, 1.0, 24).unsqueeze(0).repeat(4, 1)
    gasf = compute_gasf_tensor(seq, gaf_size=24)
    assert gasf.shape == (4, 1, 24, 24)
    assert torch.allclose(gasf, gasf.transpose(-1, -2), atol=1e-5)
    assert float(gasf.min()) >= -1.0001 and float(gasf.max()) <= 1.0001

    sent = TreeStructuredSentimentEncoder()
    s_pos = sent.score_text("Strong profit growth and earnings beat expectations")
    s_neg = sent.score_text("Not strong growth, warning of weak revenue decline")
    assert s_pos > 0.2
    assert s_neg < s_pos


def test_end_to_end_walk_forward_and_future_forecast() -> None:
    cfg = AlphaPulseConfig()
    cfg.data.lookback_window = 24
    cfg.data.forecast_horizon = 4
    cfg.transformer.epochs = 4
    cfg.transformer.d_model = 32
    cfg.transformer.nhead = 4
    cfg.transformer.num_encoder_layers = 2
    cfg.transformer.dim_feedforward = 64
    cfg.walk_forward.min_train_size = 180
    cfg.walk_forward.val_size = 30
    cfg.walk_forward.test_size = 30
    cfg.walk_forward.step_size = 40

    bundle = generate_synthetic_market_bundle(n_days=380, seed=42)
    engine = AlphaPulseEngine(cfg)
    dataset = engine.prepare_dataset(bundle)

    # Verificar embargo estricto en folds
    validator = WalkForwardValidator(cfg)
    folds = validator.generate_folds(len(dataset.sample_dates), cfg.data.forecast_horizon)
    for tr_sl, va_sl, te_sl in folds:
        assert va_sl.start - tr_sl.stop == cfg.data.forecast_horizon
        assert te_sl.start - va_sl.stop == cfg.data.forecast_horizon

    wf_report = engine.run_walk_forward(bundle)
    assert wf_report["n_folds"] >= 1
    assert "rmse_price" in wf_report["overall_predictive"]
    assert "sharpe_ratio" in wf_report["overall_financial"]

    engine.fit(bundle)
    diagnostics, forecast_df = engine.predict_future(bundle)
    assert diagnostics.predicted_prices_q.shape == (4, 3)
    # Monotonía de cuantiles q10 <= q50 <= q90
    assert np.all(forecast_df["price_q10"] <= forecast_df["price_q50"] + 1e-6)
    assert np.all(forecast_df["price_q50"] <= forecast_df["price_q90"] + 1e-6)
    state = engine.get_system_state()
    assert all(state[f"module{i}"]["fitted"] for i in range(1, 6))


def test_checkpoint_save_load_and_cache_hit(tmp_path) -> None:
    cfg = AlphaPulseConfig()
    cfg.data.lookback_window = 24
    cfg.data.forecast_horizon = 4
    cfg.transformer.epochs = 3
    cfg.transformer.d_model = 16
    cfg.transformer.num_encoder_layers = 1
    cfg.transformer.dim_feedforward = 32

    bundle = generate_synthetic_market_bundle(n_days=220, seed=99)

    engine1, hit1 = load_or_fit_engine(cfg, bundle, cache_dir=tmp_path)
    assert hit1 is False
    diag1, fc1 = engine1.predict_future(bundle)

    engine2, hit2 = load_or_fit_engine(cfg, bundle, cache_dir=tmp_path)
    assert hit2 is True
    diag2, fc2 = engine2.predict_future(bundle)

    assert np.allclose(fc1["price_q50"].to_numpy(), fc2["price_q50"].to_numpy(), atol=1e-6)
    assert diag1.hopfield_pattern == diag2.hopfield_pattern
    assert diag1.fuzzy_art_regime == diag2.fuzzy_art_regime

    # Cambio de configuración o force_retrain invalida/evita caché
    _, hit3 = load_or_fit_engine(cfg, bundle, cache_dir=tmp_path, force_retrain=True)
    assert hit3 is False

    cfg.data.forecast_horizon = 5
    _, hit4 = load_or_fit_engine(cfg, bundle, cache_dir=tmp_path)
    assert hit4 is False
