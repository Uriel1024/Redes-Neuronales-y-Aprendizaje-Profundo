"""Cargador de datos bursátiles mediante la API de yfinance."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from alphapulse.config import DataConfig
from alphapulse.core.base import MarketBundle


def _extract_ticker_ohlcv(raw: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Extrae columnas OHLCV estándar sin importar el formato MultiIndex de yfinance."""
    if isinstance(raw.columns, pd.MultiIndex):
        level_0 = raw.columns.get_level_values(0)
        level_1 = raw.columns.get_level_values(1)
        if ticker in level_1:
            df = raw.xs(ticker, axis=1, level=1).copy()
        elif ticker in level_0:
            df = raw.xs(ticker, axis=1, level=0).copy()
        else:
            raise KeyError(f"Ticker '{ticker}' no encontrado en la descarga de yfinance.")
    else:
        df = raw.copy()

    expected = ["Open", "High", "Low", "Close", "Volume"]
    missing = [col for col in expected if col not in df.columns]
    if missing:
        raise ValueError(f"Faltan columnas OHLCV {missing} para {ticker}.")

    df = df[expected].dropna(subset=["Close"]).sort_index()
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    return df


class YFinanceMarketLoader:
    """Cliente modular para descargar series OHLCV, macro, opciones y noticias con yfinance."""

    def __init__(self, config: DataConfig) -> None:
        self.config = config

    def load(self, preloaded_raw: pd.DataFrame | None = None) -> MarketBundle:
        """Descarga todos los insumos disponibles desde Yahoo Finance en una sola descarga OHLCV."""
        try:
            import yfinance as yf
        except ImportError as exc:
            raise ImportError(
                "El paquete 'yfinance' es requerido. Instálalo con `pip install yfinance`."
            ) from exc

        tickers = list(dict.fromkeys([self.config.target_ticker, *self.config.universe_tickers]))
        all_ohlcv_tickers = list(dict.fromkeys([*tickers, *self.config.macro_tickers]))

        if preloaded_raw is None:
            raw_all = yf.download(
                tickers=all_ohlcv_tickers,
                period=self.config.period,
                interval=self.config.interval,
                auto_adjust=True,
                progress=False,
                group_by="ticker",
                threads=True,
            )
        else:
            raw_all = preloaded_raw

        if raw_all is None or raw_all.empty:
            raise RuntimeError("yfinance devolvió un DataFrame vacío para el universo solicitado.")

        ohlcv_target = _extract_ticker_ohlcv(raw_all, self.config.target_ticker)

        close_cols: dict[str, pd.Series] = {}
        for ticker in tickers:
            try:
                t_df = _extract_ticker_ohlcv(raw_all, ticker)
                close_cols[ticker] = t_df["Close"]
            except Exception:
                continue

        close_universe = pd.DataFrame(close_cols).reindex(ohlcv_target.index).ffill().bfill()
        macro_data = self._extract_macro_from_raw(raw_all, ohlcv_target.index)
        options_surface = (
            self._load_options_surface(
                yf,
                self.config.target_ticker,
                fallback_spot=float(ohlcv_target["Close"].iloc[-1]),
            )
            if self.config.fetch_options
            else None
        )
        news_items = (
            self._load_news(yf, self.config.target_ticker)
            if self.config.fetch_news
            else []
        )

        return MarketBundle(
            target_ticker=self.config.target_ticker,
            ohlcv_target=ohlcv_target,
            close_universe=close_universe,
            macro_data=macro_data,
            options_surface=options_surface,
            news_items=news_items,
            source="yfinance",
        )

    @staticmethod
    def download_raw_ohlcv(
        tickers: list[str],
        period: str = "3y",
        interval: str = "1d",
    ) -> pd.DataFrame:
        """Descarga OHLCV de múltiples tickers (acciones + macro) en una única llamada."""
        import yfinance as yf

        unique_tickers = list(dict.fromkeys(tickers))
        raw = yf.download(
            tickers=unique_tickers,
            period=period,
            interval=interval,
            auto_adjust=True,
            progress=False,
            group_by="ticker",
            threads=True,
        )
        if raw is None or raw.empty:
            raise RuntimeError("yfinance devolvió un DataFrame vacío para el universo solicitado.")
        return raw

    def _extract_macro_from_raw(self, raw_all: pd.DataFrame, target_index: pd.DatetimeIndex) -> pd.DataFrame:
        macro_cols: dict[str, pd.Series] = {}
        if not self.config.macro_tickers:
            return pd.DataFrame(index=target_index)

        for ticker in self.config.macro_tickers:
            try:
                m_df = _extract_ticker_ohlcv(raw_all, ticker)
                clean_name = ticker.replace("^", "").lower()
                macro_cols[clean_name] = m_df["Close"]
            except Exception:
                continue

        return pd.DataFrame(macro_cols).reindex(target_index).ffill().bfill()

    def _load_options_surface(
        self, yf: Any, ticker: str, fallback_spot: float | None = None
    ) -> pd.DataFrame | None:
        """Obtiene malla (moneyness, dte, impliedVolatility) de la cadena de opciones."""
        try:
            tk = yf.Ticker(ticker)
            expirations = list(tk.options or [])[:2]
            if not expirations:
                return None

            spot = fallback_spot
            if spot is None or not np.isfinite(spot) or spot <= 0:
                hist = tk.history(period="5d")
                valid_close = hist["Close"].dropna() if not hist.empty and "Close" in hist else pd.Series(dtype=float)
                spot = float(valid_close.iloc[-1]) if not valid_close.empty else None
            if spot is None or not np.isfinite(spot) or spot <= 0:
                return None

            now = datetime.now(timezone.utc).date()
            parts: list[pd.DataFrame] = []
            for exp in expirations:
                exp_date = datetime.strptime(exp, "%Y-%m-%d").date()
                dte = max((exp_date - now).days, 1)
                chain = tk.option_chain(exp)
                for df_side in (chain.calls, chain.puts):
                    if df_side is None or df_side.empty:
                        continue
                    sub = df_side[["strike", "impliedVolatility"]].dropna()
                    sub = sub[(sub["impliedVolatility"] > 0.01) & (sub["impliedVolatility"] < 3.0)]
                    if not sub.empty:
                        parts.append(
                            pd.DataFrame(
                                {
                                    "moneyness": sub["strike"].to_numpy(dtype=np.float64) / spot,
                                    "dte": float(dte),
                                    "implied_vol": sub["impliedVolatility"].to_numpy(dtype=np.float64),
                                }
                            )
                        )
            return pd.concat(parts, ignore_index=True) if parts else None
        except Exception:
            return None

    def _load_news(self, yf: Any, ticker: str) -> list[dict[str, Any]]:
        try:
            tk = yf.Ticker(ticker)
            raw_news = tk.news or []
            parsed: list[dict[str, Any]] = []
            for item in raw_news[:15]:
                content = item.get("content", item)
                title = content.get("title", "")
                summary = content.get("summary", "")
                if title:
                    parsed.append({"title": str(title), "summary": str(summary)})
            return parsed
        except Exception:
            return []


def generate_synthetic_market_bundle(
    target_ticker: str = "AAPL",
    universe_tickers: list[str] | None = None,
    n_days: int = 800,
    seed: int = 42,
) -> MarketBundle:
    """Generador determinista offline para pruebas unitarias y simulación sin red."""
    rng = np.random.default_rng(seed)
    tickers = list(dict.fromkeys([target_ticker, *(universe_tickers or ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "SPY"])]))
    dates = pd.bdate_range(end=pd.Timestamp("2026-11-30"), periods=n_days)

    # Factor común de mercado + componente idiosincrático con regímenes de volatilidad
    market_vol = np.where((np.arange(n_days) > 350) & (np.arange(n_days) < 430), 0.022, 0.010)
    market_factor = rng.normal(0.0004, market_vol)

    close_dict: dict[str, np.ndarray] = {}
    ohlcv_target = None

    for idx, ticker in enumerate(tickers):
        beta = 0.8 + 0.15 * (idx % 4)
        idio = rng.normal(0.0002, 0.009, size=n_days)
        log_ret = beta * market_factor + idio
        close = 100.0 * (1.0 + 0.1 * idx) * np.exp(np.cumsum(log_ret))
        open_p = close * np.exp(rng.normal(0.0, 0.004, size=n_days))
        spread = np.abs(rng.normal(0.008, 0.004, size=n_days))
        high = np.maximum(open_p, close) * (1.0 + spread)
        low = np.minimum(open_p, close) * (1.0 - spread)
        volume = rng.lognormal(mean=16.5, sigma=0.35, size=n_days)
        close_dict[ticker] = close

        if ticker == target_ticker:
            ohlcv_target = pd.DataFrame(
                {"Open": open_p, "High": high, "Low": low, "Close": close, "Volume": volume},
                index=dates,
            )

    close_universe = pd.DataFrame(close_dict, index=dates)
    vix = np.clip(16.0 + 450.0 * market_vol + rng.normal(0.0, 1.2, size=n_days), 10.0, 60.0)
    gspc = 4200.0 * np.exp(np.cumsum(market_factor))
    macro_data = pd.DataFrame({"vix": vix, "gspc": gspc}, index=dates)

    # Superficie de opciones sintética (smile de volatilidad)
    m_grid = np.linspace(0.8, 1.2, 15)
    dte_grid = np.array([14.0, 30.0, 60.0, 90.0])
    opt_rows = []
    for m in m_grid:
        for dte in dte_grid:
            iv = 0.22 + 0.55 * (m - 1.0) ** 2 + 0.04 * np.sqrt(30.0 / dte)
            opt_rows.append({"moneyness": float(m), "dte": float(dte), "implied_vol": float(iv)})

    news_items = [
        {"title": f"{target_ticker} beats quarterly earnings expectations on strong cloud growth", "summary": "Revenue rose solidly."},
        {"title": f"Analysts maintain positive outlook for {target_ticker} AI demand", "summary": "Margins remained resilient."},
    ]

    return MarketBundle(
        target_ticker=target_ticker,
        ohlcv_target=ohlcv_target,
        close_universe=close_universe,
        macro_data=macro_data,
        options_surface=pd.DataFrame(opt_rows),
        news_items=news_items,
        source="synthetic",
    )
