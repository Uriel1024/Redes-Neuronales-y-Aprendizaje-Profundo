"""Ingeniería de características causales para AlphaPulse Engine."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from alphapulse.core.base import MarketBundle


@dataclass
class FeatureDataset:
    """Dataset secuencial listo para entrenamiento walk-forward e inferencia futura."""

    dates: pd.DatetimeIndex
    feature_names: list[str]
    features_df: pd.DataFrame
    close_prices: np.ndarray  # (T,)
    log_returns: np.ndarray  # (T,)
    universe_returns: pd.DataFrame  # (T, M)
    X_windows: np.ndarray  # (N_samples, L, D)
    y_cum_log_returns: np.ndarray  # (N_samples, H)
    sample_dates: pd.DatetimeIndex  # (N_samples,)
    sample_base_close: np.ndarray  # (N_samples,) precio C_t en el último día de la ventana
    sample_future_prices: np.ndarray  # (N_samples, H)
    latest_window: np.ndarray  # (1, L, D) ventana más reciente hasta T para pronóstico real futuro
    latest_close: float
    latest_date: pd.Timestamp


def _compute_rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0).rolling(window).mean()
    loss = (-delta.clip(upper=0.0)).rolling(window).mean()
    rs = gain / (loss + 1e-8)
    return (100.0 - (100.0 / (1.0 + rs))) / 100.0


def build_feature_dataset(
    bundle: MarketBundle,
    lookback_window: int = 60,
    forecast_horizon: int = 5,
) -> FeatureDataset:
    """Construye matriz de características estrictamente causales y ventanas multi-horizonte."""
    df = bundle.ohlcv_target.copy()
    close = df["Close"].astype(float)
    open_p = df["Open"].astype(float)
    high = df["High"].astype(float)
    low = df["Low"].astype(float)
    volume = df["Volume"].astype(float).replace(0.0, np.nan).ffill().fillna(1.0)

    log_ret_1d = np.log(close / close.shift(1))
    feat = pd.DataFrame(index=df.index)

    # Retornos y velas estacionarias
    feat["log_ret_1d"] = log_ret_1d
    feat["log_ret_5d"] = np.log(close / close.shift(5))
    feat["log_ret_20d"] = np.log(close / close.shift(20))
    feat["oc_return"] = np.log(close / (open_p + 1e-8))
    feat["hl_range"] = (high - low) / (close + 1e-8)

    # Proxies de microestructura OHLCV (sustitutos causales del libro de órdenes en yfinance)
    vol_sma_20 = volume.rolling(20).mean()
    feat["rel_volume_20"] = volume / (vol_sma_20 + 1e-8)
    feat["log_vol_change"] = np.log((volume + 1.0) / (volume.shift(1) + 1.0))
    dollar_vol = close * volume
    feat["amihud_illiquidity"] = (log_ret_1d.abs() / (dollar_vol + 1e-8)) * 1e9

    # Volatilidad y ATR relativo
    feat["vol_20"] = log_ret_1d.rolling(20).std()
    feat["vol_60"] = log_ret_1d.rolling(60).std()
    prev_close = close.shift(1)
    true_range = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    feat["atr_rel_14"] = true_range.rolling(14).mean() / (close + 1e-8)

    # Indicadores técnicos
    feat["rsi_14"] = _compute_rsi(close, 14)
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = (ema12 - ema26) / (close + 1e-8)
    macd_signal = macd.ewm(span=9, adjust=False).mean()
    feat["macd_hist"] = macd - macd_signal

    sma20 = close.rolling(20).mean()
    std20 = close.rolling(20).std()
    sma50 = close.rolling(50).mean()
    feat["sma_ratio_20"] = (close / (sma20 + 1e-8)) - 1.0
    feat["sma_ratio_50"] = (close / (sma50 + 1e-8)) - 1.0
    feat["bb_percent_b"] = (close - (sma20 - 2.0 * std20)) / (4.0 * std20 + 1e-8)
    feat["bb_width"] = (4.0 * std20) / (sma20 + 1e-8)

    # Contexto macroeconómico
    macro = bundle.macro_data.reindex(df.index).ffill().bfill()
    if "vix" in macro.columns:
        feat["vix_level"] = macro["vix"] / 100.0
        feat["vix_change"] = macro["vix"].pct_change().fillna(0.0)
    else:
        feat["vix_level"] = feat["vol_20"].fillna(0.015) * np.sqrt(252)
        feat["vix_change"] = 0.0

    if "gspc" in macro.columns:
        feat["sp500_ret_1d"] = np.log(macro["gspc"] / macro["gspc"].shift(1))
    else:
        feat["sp500_ret_1d"] = log_ret_1d

    # Retornos del universo para Autoencoder y SOM
    univ_returns = np.log(bundle.close_universe / bundle.close_universe.shift(1)).reindex(df.index)

    # Limpiar calentamiento inicial de ventanas móviles (primeros 60 días)
    valid_mask = feat.notna().all(axis=1) & univ_returns.notna().all(axis=1)
    feat = feat.loc[valid_mask].copy()
    close_clean = close.loc[feat.index].to_numpy(dtype=np.float64)
    log_ret_clean = feat["log_ret_1d"].to_numpy(dtype=np.float64)
    univ_returns = univ_returns.loc[feat.index].copy()

    feat_values = feat.to_numpy(dtype=np.float32)
    T = len(feat)
    if T <= lookback_window + forecast_horizon:
        raise ValueError(
            f"Serie insuficiente ({T} puntos válidos) para lookback={lookback_window} y horizon={forecast_horizon}."
        )

    X_list: list[np.ndarray] = []
    y_list: list[np.ndarray] = []
    base_closes: list[float] = []
    future_prices_list: list[np.ndarray] = []
    sample_dates_idx: list[pd.Timestamp] = []

    for end_idx in range(lookback_window - 1, T - forecast_horizon):
        start_idx = end_idx - lookback_window + 1
        X_list.append(feat_values[start_idx : end_idx + 1])
        c_t = close_clean[end_idx]
        c_future = close_clean[end_idx + 1 : end_idx + 1 + forecast_horizon]
        y_list.append(np.log(c_future / c_t).astype(np.float32))
        base_closes.append(float(c_t))
        future_prices_list.append(c_future.astype(np.float64))
        sample_dates_idx.append(feat.index[end_idx])

    latest_window = feat_values[T - lookback_window : T][None, :, :]

    return FeatureDataset(
        dates=feat.index,
        feature_names=list(feat.columns),
        features_df=feat,
        close_prices=close_clean,
        log_returns=log_ret_clean,
        universe_returns=univ_returns,
        X_windows=np.stack(X_list, axis=0),
        y_cum_log_returns=np.stack(y_list, axis=0),
        sample_dates=pd.DatetimeIndex(sample_dates_idx),
        sample_base_close=np.asarray(base_closes, dtype=np.float64),
        sample_future_prices=np.stack(future_prices_list, axis=0),
        latest_window=latest_window,
        latest_close=float(close_clean[-1]),
        latest_date=feat.index[-1],
    )
