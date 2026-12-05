"""Métricas predictivas (ML) y financieras de desempeño para AlphaPulse Engine."""

from __future__ import annotations

import numpy as np


def compute_predictive_metrics(
    actual_prices: np.ndarray,
    pred_prices_q: np.ndarray,
    actual_cum_returns: np.ndarray,
    pred_returns_q: np.ndarray,
) -> dict[str, float]:
    """Calcula MSE, RMSE, MAE, MAPE, Exactitud Direccional, F1 y cobertura cuantílica."""
    # Usamos la mediana (índice central de cuantiles) y horizonte h=1 para métricas direccionales
    median_idx = pred_prices_q.shape[-1] // 2
    pred_med_price = pred_prices_q[:, :, median_idx]
    pred_med_ret = pred_returns_q[:, :, median_idx]

    diff_p = pred_med_price - actual_prices
    mse_price = float(np.mean(diff_p**2))
    rmse_price = float(np.sqrt(mse_price))
    mae_price = float(np.mean(np.abs(diff_p)))
    mape_price = float(np.mean(np.abs(diff_p) / np.maximum(np.abs(actual_prices), 1e-8)) * 100.0)

    # Dirección a 1 día (h=0)
    true_dir = (actual_cum_returns[:, 0] > 0.0).astype(int)
    pred_dir = (pred_med_ret[:, 0] > 0.0).astype(int)
    dir_acc = float(np.mean(true_dir == pred_dir)) if len(true_dir) else 0.0

    tp = int(np.sum((true_dir == 1) & (pred_dir == 1)))
    fp = int(np.sum((true_dir == 0) & (pred_dir == 1)))
    fn = int(np.sum((true_dir == 1) & (pred_dir == 0)))
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    dir_f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    # Cobertura del intervalo [q_low, q_high]
    low_p = pred_prices_q[:, :, 0]
    high_p = pred_prices_q[:, :, -1]
    coverage_80 = float(np.mean((actual_prices >= low_p) & (actual_prices <= high_p)))

    return {
        "mse_price": mse_price,
        "rmse_price": rmse_price,
        "mae_price": mae_price,
        "mape_percent": mape_price,
        "directional_accuracy": dir_acc,
        "directional_f1": float(dir_f1),
        "interval_coverage": coverage_80,
    }


def compute_financial_metrics(
    realized_1d_log_returns: np.ndarray,
    predicted_1d_log_returns: np.ndarray,
    safeguard_passed: np.ndarray,
    transaction_cost_bps: float = 5.0,
) -> dict[str, float]:
    """Simula estrategia diaria gobernada por Transformer + Salvaguarda McCulloch-Pitts."""
    r_real = np.asarray(realized_1d_log_returns, dtype=np.float64)
    r_pred = np.asarray(predicted_1d_log_returns, dtype=np.float64)
    safe = np.asarray(safeguard_passed, dtype=bool)

    raw_signal = np.where(r_pred > 0.0, 1.0, -1.0)
    positions = np.where(safe, raw_signal, 0.0)

    prev_pos = np.concatenate([[0.0], positions[:-1]])
    turnover = np.abs(positions - prev_pos)
    cost = turnover * (transaction_cost_bps / 10000.0)

    strat_simple_ret = positions * (np.exp(r_real) - 1.0) - cost
    bh_simple_ret = np.exp(r_real) - 1.0

    equity = np.cumprod(1.0 + strat_simple_ret)
    bh_equity = np.cumprod(1.0 + bh_simple_ret)

    n = max(len(strat_simple_ret), 1)
    mean_r = float(np.mean(strat_simple_ret))
    std_r = float(np.std(strat_simple_ret))
    sharpe = float(np.sqrt(252.0) * mean_r / std_r) if std_r > 1e-8 else 0.0

    bh_std = float(np.std(bh_simple_ret))
    bh_sharpe = float(np.sqrt(252.0) * np.mean(bh_simple_ret) / bh_std) if bh_std > 1e-8 else 0.0

    peak = np.maximum.accumulate(np.insert(equity, 0, 1.0))[1:]
    drawdowns = (equity - peak) / np.maximum(peak, 1e-8)
    max_dd = float(np.min(drawdowns)) if len(drawdowns) else 0.0

    cum_ret = float(equity[-1] - 1.0) if len(equity) else 0.0
    bh_cum_ret = float(bh_equity[-1] - 1.0) if len(bh_equity) else 0.0

    cagr = float((max(equity[-1], 1e-6) ** (252.0 / n)) - 1.0) if len(equity) else 0.0
    calmar = float(cagr / abs(max_dd)) if abs(max_dd) > 1e-8 else 0.0

    return {
        "sharpe_ratio": sharpe,
        "max_drawdown": max_dd,
        "calmar_ratio": calmar,
        "cumulative_return": cum_ret,
        "active_ratio": float(np.mean(positions != 0.0)),
        "buy_hold_return": bh_cum_ret,
        "buy_hold_sharpe": bh_sharpe,
    }
