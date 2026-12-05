"""Pruebas de lógica multi-empresa e interfaz gráfica de AlphaPulse Engine."""

from __future__ import annotations

import tkinter as tk

from alphapulse.config import AlphaPulseConfig
from alphapulse.gui import (
    AlphaPulseGUI,
    parse_company_selection,
    run_single_company_forecast,
)


def test_parse_company_selection_deduplicates_and_formats() -> None:
    res = parse_company_selection(["AAPL", "NVDA"], "nvda, tsla; orcl")
    tickers = [t for t, _ in res]
    assert tickers == ["AAPL", "NVDA", "TSLA", "ORCL"]
    assert res[0] == ("AAPL", "Apple Inc.")
    assert res[3] == ("ORCL", "ORCL")


def test_gui_multi_company_forecast_and_rendering(tmp_path) -> None:
    cfg = AlphaPulseConfig()
    cfg.data.lookback_window = 24
    cfg.data.forecast_horizon = 5
    cfg.transformer.epochs = 3
    cfg.transformer.d_model = 32
    cfg.transformer.nhead = 4
    cfg.transformer.num_encoder_layers = 2
    cfg.transformer.dim_feedforward = 64

    universe = ["AAPL", "MSFT", "NVDA"]
    results = [
        run_single_company_forecast(
            ticker=t,
            company_name=name,
            base_config=cfg,
            universe_tickers=universe,
            use_synthetic=True,
            run_walk_forward=False,
            cache_dir=tmp_path,
        )
        for t, name in [("AAPL", "Apple Inc."), ("NVDA", "NVIDIA Corp.")]
    ]
    assert len(results) == 2
    for res in results:
        assert len(res.forecast_df) == 5

    root = tk.Tk()
    root.withdraw()
    try:
        app = AlphaPulseGUI(root)
        for res in results:
            app._results[res.ticker] = res
            app._insert_summary_row(res)
        app._display_company("NVDA")
        assert len(app.summary_tree.get_children()) == 2
        assert len(app.detail_tree.get_children()) == 5
        assert "NVDA" in app.card_vars["company"].get()
    finally:
        root.destroy()
