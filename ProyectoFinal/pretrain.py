"""Script de preentrenamiento en lote para generar checkpoints de AlphaPulse Engine."""

from __future__ import annotations

import argparse
import copy
import time

from alphapulse.cache import DEFAULT_CHECKPOINT_DIR, get_checkpoint_path, load_or_fit_engine
from alphapulse.config import AlphaPulseConfig
from alphapulse.data.yfinance_loader import YFinanceMarketLoader, generate_synthetic_market_bundle
from alphapulse.gui import COMPANIES_CATALOG


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Preentrena y guarda checkpoints por ticker para acelerar la CLI y la GUI."
    )
    parser.add_argument(
        "--tickers",
        nargs="+",
        default=[t for t, _ in COMPANIES_CATALOG],
        help="Tickers a preentrenar (por defecto todo el catálogo de la GUI).",
    )
    parser.add_argument("--period", type=str, default="3y", help="Periodo histórico (ej. 2y, 3y, 5y).")
    parser.add_argument("--horizon", type=int, default=5, help="Horizonte de pronóstico en días hábiles.")
    parser.add_argument("--epochs", type=int, default=15, help="Épocas de entrenamiento del Transformer.")
    parser.add_argument("--synthetic", action="store_true", help="Preentrenar usando datos sintéticos offline.")
    parser.add_argument("--force", action="store_true", help="Reentrenar aunque ya exista un checkpoint vigente.")
    parser.add_argument("--cache-dir", type=str, default=str(DEFAULT_CHECKPOINT_DIR), help="Directorio destino.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base_cfg = AlphaPulseConfig()
    base_cfg.data.period = args.period
    base_cfg.data.forecast_horizon = args.horizon
    base_cfg.transformer.epochs = args.epochs

    base_universe = list(base_cfg.data.universe_tickers)
    tickers = [t.strip().upper() for t in args.tickers if t.strip()]

    preloaded_raw = None
    if not args.synthetic and len(tickers) > 1:
        all_ohlcv = list(dict.fromkeys([*base_universe, *tickers, *base_cfg.data.macro_tickers]))
        print(f"Descargando histórico compartido para {len(tickers)} empresas...")
        preloaded_raw = YFinanceMarketLoader.download_raw_ohlcv(
            all_ohlcv,
            period=base_cfg.data.period,
            interval=base_cfg.data.interval,
        )

    t_total = time.perf_counter()
    for idx, ticker in enumerate(tickers, start=1):
        cfg = copy.deepcopy(base_cfg)
        cfg.data.target_ticker = ticker
        cfg.data.universe_tickers = list(dict.fromkeys([ticker, *base_universe]))

        if args.synthetic:
            bundle = generate_synthetic_market_bundle(
                target_ticker=ticker,
                universe_tickers=cfg.data.universe_tickers,
                seed=cfg.seed + sum(ord(c) for c in ticker),
            )
        else:
            bundle = YFinanceMarketLoader(cfg.data).load(preloaded_raw=preloaded_raw)

        t0 = time.perf_counter()
        _, from_cache = load_or_fit_engine(
            cfg,
            bundle,
            cache_dir=args.cache_dir,
            force_retrain=args.force,
            use_cache=True,
        )
        elapsed = time.perf_counter() - t0
        ckpt = get_checkpoint_path(cfg, bundle.source, cache_dir=args.cache_dir)
        status = "CACHÉ VIGENTE" if from_cache else "ENTRENADO"
        print(f"[{idx}/{len(tickers)}] {ticker:<5} -> {status} ({elapsed:.2f}s) | {ckpt}")

    print(f"\nPreentrenamiento finalizado en {time.perf_counter() - t_total:.2f}s.")


if __name__ == "__main__":
    main()
