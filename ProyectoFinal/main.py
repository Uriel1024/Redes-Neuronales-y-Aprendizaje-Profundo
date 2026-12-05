"""CLI y punto de entrada de AlphaPulse Engine (Transformer + yfinance)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from alphapulse.cache import DEFAULT_CHECKPOINT_DIR, load_or_fit_engine
from alphapulse.config import AlphaPulseConfig
from alphapulse.data.yfinance_loader import YFinanceMarketLoader, generate_synthetic_market_bundle
from alphapulse.pipeline import AlphaPulseEngine


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="AlphaPulse Engine: Pronóstico bursátil multi-horizonte con Transformer y yfinance."
    )
    parser.add_argument("--ticker", type=str, default="AAPL", help="Ticker objetivo (ej. AAPL, MSFT, NVDA).")
    parser.add_argument(
        "--universe",
        nargs="+",
        default=["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "SPY"],
        help="Universo de activos para Autoencoder y SOM 2D.",
    )
    parser.add_argument("--period", type=str, default="3y", help="Periodo histórico yfinance (ej. 2y, 3y, 5y).")
    parser.add_argument("--horizon", type=int, default=5, help="Horizonte de pronóstico futuro en días hábiles.")
    parser.add_argument("--epochs", type=int, default=15, help="Épocas de entrenamiento del Transformer.")
    parser.add_argument("--synthetic", action="store_true", help="Usar datos sintéticos offline para pruebas.")
    parser.add_argument("--skip-walk-forward", action="store_true", help="Omitir validación walk-forward.")
    parser.add_argument("--retrain", action="store_true", help="Forzar reentrenamiento ignorando checkpoints guardados.")
    parser.add_argument("--no-cache", action="store_true", help="No leer ni guardar checkpoints preentrenados.")
    parser.add_argument("--cache-dir", type=str, default=str(DEFAULT_CHECKPOINT_DIR), help="Directorio de checkpoints.")
    parser.add_argument("--cache-hours", type=float, default=24.0, help="Vigencia máxima del checkpoint en horas.")
    parser.add_argument("--plot-out", type=str, default="", help="Ruta opcional para guardar gráfica PNG.")
    return parser.parse_args()


def _save_forecast_plot(
    plot_path: str,
    ticker: str,
    history_dates,
    history_close,
    forecast_df,
    wf_report: dict | None,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n_rows = 2 if wf_report is not None else 1
    fig, axes = plt.subplots(n_rows, 1, figsize=(11, 4.5 * n_rows))
    ax0 = axes[0] if n_rows == 2 else axes

    tail_n = min(60, len(history_close))
    h_dates = history_dates[-tail_n:]
    h_close = history_close[-tail_n:]
    ax0.plot(h_dates, h_close, label=f"Histórico {ticker}", color="#1f77b4", linewidth=2)
    ax0.plot(
        [h_dates[-1], *forecast_df["date"]],
        [h_close[-1], *forecast_df["price_q50"]],
        label="Pronóstico Transformer (Mediana q50)",
        color="#d62728",
        marker="o",
        linewidth=2,
    )
    ax0.fill_between(
        forecast_df["date"],
        forecast_df["price_q10"],
        forecast_df["price_q90"],
        color="#d62728",
        alpha=0.2,
        label="Banda Cuantílica [q10, q90]",
    )
    ax0.set_title(f"AlphaPulse Engine — Pronóstico Multi-Horizonte ({ticker})")
    ax0.set_ylabel("Precio (USD)")
    ax0.grid(alpha=0.3)
    ax0.legend()

    if wf_report is not None:
        ax1 = axes[1]
        oos_dates = wf_report["oos_dates"]
        actual_1d = wf_report["oos_actual_prices"][:, 0]
        pred_1d = wf_report["oos_pred_prices_q"][:, 0, 1]
        ax1.plot(oos_dates, actual_1d, label="Precio Real (t+1)", color="#2ca02c", linewidth=1.6)
        ax1.plot(oos_dates, pred_1d, label="Predicción Walk-Forward (t+1)", color="#ff7f0e", linewidth=1.4, linestyle="--")
        ax1.set_title("Validación Walk-Forward Fuera de Muestra (t+1)")
        ax1.set_ylabel("Precio (USD)")
        ax1.grid(alpha=0.3)
        ax1.legend()

    fig.tight_layout()
    out = Path(plot_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    cfg = AlphaPulseConfig()
    cfg.data.target_ticker = args.ticker
    cfg.data.universe_tickers = list(dict.fromkeys([args.ticker, *args.universe]))
    cfg.data.period = args.period
    cfg.data.forecast_horizon = args.horizon
    cfg.transformer.epochs = args.epochs

    if args.synthetic:
        bundle = generate_synthetic_market_bundle(
            target_ticker=cfg.data.target_ticker,
            universe_tickers=cfg.data.universe_tickers,
        )
    else:
        bundle = YFinanceMarketLoader(cfg.data).load()

    wf_report = None
    if not args.skip_walk_forward:
        engine_wf = AlphaPulseEngine(cfg)
        wf_report = engine_wf.run_walk_forward(bundle)
        print("\n=== VALIDACIÓN WALK-FORWARD (OUT-OF-SAMPLE) ===")
        print(f"Folds evaluados: {wf_report['n_folds']}")
        print("Métricas Predictivas:", json.dumps(wf_report["overall_predictive"], indent=2))
        print("Métricas Financieras:", json.dumps(wf_report["overall_financial"], indent=2))

    engine, from_cache = load_or_fit_engine(
        cfg,
        bundle,
        cache_dir=args.cache_dir,
        max_age_hours=args.cache_hours,
        force_retrain=args.retrain,
        use_cache=not args.no_cache,
    )
    diagnostics, forecast_df = engine.predict_future(bundle)

    model_mode = "caché" if from_cache else "entrenado"
    print(f"\n=== DIAGNÓSTICO MODULAR ({bundle.target_ticker} | fuente={bundle.source} | modelo={model_mode}) ===")
    print(f"Módulo 1 (McCulloch-Pitts): passed={diagnostics.safeguard_passed}, inhibited={diagnostics.inhibited}, score={diagnostics.safeguard_score:.2f}")
    print(f"Módulo 2 (MLP Tendencia):   P(alza t+1)={diagnostics.baseline_direction_prob:.3f}")
    print(f"Módulo 3 (Hopfield & RBF):  patrón={diagnostics.hopfield_pattern} (E={diagnostics.hopfield_energy:.3f}), IV_30d={diagnostics.rbf_implied_vol:.3f}")
    print(f"Módulo 4 (SOM & Fuzzy ART): portafolio={diagnostics.som_diversified_tickers}, régimen={diagnostics.fuzzy_art_regime}")
    print(f"Módulo 5 (AE & Sentimiento): riesgo_sistémico_mse={diagnostics.systemic_risk_mse:.4f}, sentimiento={diagnostics.sentiment_score:.3f}")
    print(f"\nÚltimo cierre observado: {diagnostics.last_close:.2f}")
    print("\n=== PRONÓSTICO FUTURO MULTI-HORIZONTE (TRANSFORMER) ===")
    print(forecast_df.to_string(index=False))

    if args.plot_out and engine._dataset is not None:
        _save_forecast_plot(
            args.plot_out,
            bundle.target_ticker,
            engine._dataset.dates,
            engine._dataset.close_prices,
            forecast_df,
            wf_report,
        )
        print(f"\nGráfica guardada en: {args.plot_out}")


if __name__ == "__main__":
    main()
