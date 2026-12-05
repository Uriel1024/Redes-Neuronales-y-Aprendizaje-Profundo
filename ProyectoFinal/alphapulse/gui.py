"""Interfaz gráfica (Tkinter + Matplotlib) para AlphaPulse Engine multi-empresa."""

from __future__ import annotations

import copy
import queue
import threading
import tkinter as tk
from dataclasses import dataclass
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from alphapulse.cache import DEFAULT_CHECKPOINT_DIR, load_or_fit_engine
from alphapulse.config import AlphaPulseConfig
from alphapulse.core.base import MarketBundle, PipelineDiagnostics
from alphapulse.data.yfinance_loader import YFinanceMarketLoader, generate_synthetic_market_bundle

COMPANIES_CATALOG: list[tuple[str, str]] = [
    ("AAPL", "Apple Inc."),
    ("MSFT", "Microsoft Corp."),
    ("GOOGL", "Alphabet Inc."),
    ("AMZN", "Amazon.com Inc."),
    ("NVDA", "NVIDIA Corp."),
    ("META", "Meta Platforms Inc."),
    ("TSLA", "Tesla Inc."),
    ("NFLX", "Netflix Inc."),
    ("AMD", "Advanced Micro Devices"),
    ("JPM", "JPMorgan Chase & Co."),
    ("V", "Visa Inc."),
    ("SPY", "SPDR S&P 500 ETF"),
]
DEFAULT_SELECTED = {"AAPL", "MSFT", "NVDA"}


@dataclass
class CompanyPredictionResult:
    """Resultado completo de entrenamiento y pronóstico para una empresa."""

    ticker: str
    company_name: str
    source: str
    history_dates: pd.DatetimeIndex
    history_close: np.ndarray
    diagnostics: PipelineDiagnostics
    forecast_df: pd.DataFrame
    wf_report: dict[str, Any] | None = None
    from_cache: bool = False


def parse_company_selection(
    checked_tickers: list[str],
    custom_text: str,
) -> list[tuple[str, str]]:
    """Combina empresas marcadas y tickers personalizados sin duplicados."""
    catalog_map = dict(COMPANIES_CATALOG)
    ordered: list[tuple[str, str]] = []
    seen: set[str] = set()

    for t in checked_tickers:
        sym = t.strip().upper()
        if sym and sym not in seen:
            seen.add(sym)
            ordered.append((sym, catalog_map.get(sym, sym)))

    for raw in custom_text.replace(";", ",").split(","):
        sym = raw.strip().upper()
        if sym and sym not in seen:
            seen.add(sym)
            ordered.append((sym, catalog_map.get(sym, sym)))

    return ordered


def run_single_company_forecast(
    ticker: str,
    company_name: str,
    base_config: AlphaPulseConfig,
    universe_tickers: list[str],
    use_synthetic: bool = False,
    run_walk_forward: bool = False,
    preloaded_raw: pd.DataFrame | None = None,
    use_cache: bool = True,
    force_retrain: bool = False,
    cache_dir: str | Path = DEFAULT_CHECKPOINT_DIR,
    max_age_hours: float | None = 24.0,
) -> CompanyPredictionResult:
    """Ejecuta ingesta, entrenamiento modular (o caché) y pronóstico para un ticker."""
    cfg = copy.deepcopy(base_config)
    cfg.data.target_ticker = ticker
    cfg.data.universe_tickers = list(dict.fromkeys([ticker, *universe_tickers]))

    if use_synthetic:
        bundle: MarketBundle = generate_synthetic_market_bundle(
            target_ticker=ticker,
            universe_tickers=cfg.data.universe_tickers,
            seed=cfg.seed + sum(ord(c) for c in ticker),
        )
    else:
        bundle = YFinanceMarketLoader(cfg.data).load(preloaded_raw=preloaded_raw)

    wf_report = None
    if run_walk_forward:
        from alphapulse.pipeline import AlphaPulseEngine

        wf_report = AlphaPulseEngine(cfg).run_walk_forward(bundle)

    engine, from_cache = load_or_fit_engine(
        cfg,
        bundle,
        cache_dir=cache_dir,
        max_age_hours=max_age_hours,
        force_retrain=force_retrain,
        use_cache=use_cache,
    )
    diagnostics, forecast_df = engine.predict_future(bundle)
    assert engine._dataset is not None

    return CompanyPredictionResult(
        ticker=ticker,
        company_name=company_name,
        source=bundle.source,
        history_dates=engine._dataset.dates,
        history_close=engine._dataset.close_prices,
        diagnostics=diagnostics,
        forecast_df=forecast_df,
        wf_report=wf_report,
        from_cache=from_cache,
    )


class AlphaPulseGUI:
    """Ventana principal de AlphaPulse Engine para análisis y pronóstico multi-empresa."""

    BG_DARK = "#0f172a"
    BG_PANEL = "#1e293b"
    BG_CARD = "#263348"
    FG_TEXT = "#f1f5f9"
    FG_MUTED = "#94a3b8"
    ACCENT = "#38bdf8"
    GREEN = "#22c55e"
    RED = "#ef4444"
    AMBER = "#f59e0b"

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("AlphaPulse Engine — Pronóstico Bursátil Multi-Empresa (Transformer + yfinance)")
        self.root.geometry("1360x860")
        self.root.minsize(1120, 720)
        self.root.configure(bg=self.BG_DARK)

        self._event_queue: queue.Queue[tuple[str, Any]] = queue.Queue()
        self._worker_thread: threading.Thread | None = None
        self._results: dict[str, CompanyPredictionResult] = {}
        self._active_ticker: str | None = None

        self.company_vars: dict[str, tk.BooleanVar] = {}
        self.custom_tickers_var = tk.StringVar(value="")
        self.horizon_var = tk.IntVar(value=5)
        self.period_var = tk.StringVar(value="3y")
        self.epochs_var = tk.IntVar(value=15)
        self.walk_forward_var = tk.BooleanVar(value=False)
        self.synthetic_var = tk.BooleanVar(value=False)
        self.retrain_var = tk.BooleanVar(value=False)
        self.status_var = tk.StringVar(value="Listo. Selecciona una o más empresas y presiona 'Predecir Seleccionadas'.")

        self._configure_styles()
        self._build_layout()
        self.root.after(150, self._poll_events)

    def _configure_styles(self) -> None:
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure("TFrame", background=self.BG_DARK)
        style.configure("Panel.TFrame", background=self.BG_PANEL)
        style.configure("Card.TFrame", background=self.BG_CARD)
        style.configure("TLabel", background=self.BG_DARK, foreground=self.FG_TEXT, font=("Segoe UI", 10))
        style.configure("Panel.TLabel", background=self.BG_PANEL, foreground=self.FG_TEXT, font=("Segoe UI", 10))
        style.configure("CardTitle.TLabel", background=self.BG_CARD, foreground=self.FG_MUTED, font=("Segoe UI", 9, "bold"))
        style.configure("CardVal.TLabel", background=self.BG_CARD, foreground=self.FG_TEXT, font=("Segoe UI", 13, "bold"))
        style.configure("Header.TLabel", background=self.BG_DARK, foreground=self.ACCENT, font=("Segoe UI", 15, "bold"))
        style.configure("Section.TLabel", background=self.BG_PANEL, foreground=self.ACCENT, font=("Segoe UI", 11, "bold"))
        style.configure("TCheckbutton", background=self.BG_PANEL, foreground=self.FG_TEXT, font=("Segoe UI", 9))
        style.map("TCheckbutton", background=[("active", self.BG_PANEL)])
        style.configure("Accent.TButton", background="#0284c7", foreground="#ffffff", font=("Segoe UI", 10, "bold"), padding=8)
        style.map("Accent.TButton", background=[("active", "#0369a1"), ("disabled", "#334155")])
        style.configure("Secondary.TButton", background="#334155", foreground="#f8fafc", font=("Segoe UI", 9), padding=5)
        style.map("Secondary.TButton", background=[("active", "#475569")])

        style.configure(
            "Treeview",
            background=self.BG_PANEL,
            foreground=self.FG_TEXT,
            fieldbackground=self.BG_PANEL,
            rowheight=26,
            font=("Segoe UI", 9),
        )
        style.configure(
            "Treeview.Heading",
            background=self.BG_CARD,
            foreground=self.ACCENT,
            font=("Segoe UI", 9, "bold"),
        )
        style.map("Treeview", background=[("selected", "#0369a1")])

    def _build_layout(self) -> None:
        # Encabezado
        header = ttk.Frame(self.root, padding=(14, 10))
        header.pack(fill="x")
        ttk.Label(
            header,
            text="AlphaPulse Engine — Pronóstico Multi-Empresa con Transformer y yfinance",
            style="Header.TLabel",
        ).pack(side="left")
        ttk.Label(
            header,
            text="Módulos 1–5 (McCulloch-Pitts · MLP · Hopfield/RBF · SOM/Fuzzy ART · Multimodal Transformer)",
            foreground=self.FG_MUTED,
        ).pack(side="right")

        body = ttk.Frame(self.root, padding=(12, 0, 12, 10))
        body.pack(fill="both", expand=True)

        # Panel izquierdo de configuración y selección de empresas
        sidebar = ttk.Frame(body, style="Panel.TFrame", padding=12, width=300)
        sidebar.pack(side="left", fill="y", padx=(0, 10))
        sidebar.pack_propagate(False)

        ttk.Label(sidebar, text="1. Empresas (yfinance)", style="Section.TLabel").pack(anchor="w", pady=(0, 6))

        btn_sel_row = ttk.Frame(sidebar, style="Panel.TFrame")
        btn_sel_row.pack(fill="x", pady=(0, 6))
        ttk.Button(btn_sel_row, text="Todas", style="Secondary.TButton", command=self._select_all).pack(side="left", expand=True, fill="x", padx=(0, 3))
        ttk.Button(btn_sel_row, text="Top 3", style="Secondary.TButton", command=self._select_top3).pack(side="left", expand=True, fill="x", padx=3)
        ttk.Button(btn_sel_row, text="Limpiar", style="Secondary.TButton", command=self._clear_all).pack(side="left", expand=True, fill="x", padx=(3, 0))

        # Lista con scroll para varias empresas
        list_container = ttk.Frame(sidebar, style="Panel.TFrame")
        list_container.pack(fill="x", pady=(0, 8))
        canvas_list = tk.Canvas(list_container, bg=self.BG_PANEL, highlightthickness=0, height=225)
        scrollbar = ttk.Scrollbar(list_container, orient="vertical", command=canvas_list.yview)
        chk_frame = ttk.Frame(canvas_list, style="Panel.TFrame")
        chk_frame.bind("<Configure>", lambda _e: canvas_list.configure(scrollregion=canvas_list.bbox("all")))
        canvas_list.create_window((0, 0), window=chk_frame, anchor="nw")
        canvas_list.configure(yscrollcommand=scrollbar.set)
        canvas_list.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        for ticker, name in COMPANIES_CATALOG:
            var = tk.BooleanVar(value=(ticker in DEFAULT_SELECTED))
            self.company_vars[ticker] = var
            ttk.Checkbutton(
                chk_frame,
                text=f"{ticker:<5} — {name}",
                variable=var,
                style="TCheckbutton",
            ).pack(anchor="w", pady=1)

        ttk.Label(sidebar, text="Otros tickers (separados por coma):", style="Panel.TLabel").pack(anchor="w", pady=(4, 2))
        custom_entry = tk.Entry(
            sidebar,
            textvariable=self.custom_tickers_var,
            bg=self.BG_CARD,
            fg=self.FG_TEXT,
            insertbackground=self.FG_TEXT,
            relief="flat",
            font=("Segoe UI", 10),
        )
        custom_entry.pack(fill="x", ipady=5, pady=(0, 10))

        ttk.Label(sidebar, text="2. Parámetros del Pronóstico", style="Section.TLabel").pack(anchor="w", pady=(4, 6))

        params_grid = ttk.Frame(sidebar, style="Panel.TFrame")
        params_grid.pack(fill="x", pady=(0, 8))

        ttk.Label(params_grid, text="Días siguientes (H):", style="Panel.TLabel").grid(row=0, column=0, sticky="w", pady=4)
        tk.Spinbox(
            params_grid,
            from_=1,
            to=20,
            textvariable=self.horizon_var,
            width=7,
            bg=self.BG_CARD,
            fg=self.FG_TEXT,
            buttonbackground=self.BG_CARD,
            relief="flat",
        ).grid(row=0, column=1, sticky="e", pady=4)

        ttk.Label(params_grid, text="Histórico:", style="Panel.TLabel").grid(row=1, column=0, sticky="w", pady=4)
        ttk.Combobox(
            params_grid,
            textvariable=self.period_var,
            values=["1y", "2y", "3y", "5y"],
            state="readonly",
            width=8,
        ).grid(row=1, column=1, sticky="e", pady=4)

        ttk.Label(params_grid, text="Épocas Transformer:", style="Panel.TLabel").grid(row=2, column=0, sticky="w", pady=4)
        tk.Spinbox(
            params_grid,
            from_=5,
            to=60,
            textvariable=self.epochs_var,
            width=7,
            bg=self.BG_CARD,
            fg=self.FG_TEXT,
            buttonbackground=self.BG_CARD,
            relief="flat",
        ).grid(row=2, column=1, sticky="e", pady=4)
        params_grid.columnconfigure(0, weight=1)

        ttk.Checkbutton(
            sidebar,
            text="Ejecutar Walk-Forward (más lento)",
            variable=self.walk_forward_var,
            style="TCheckbutton",
        ).pack(anchor="w", pady=2)
        ttk.Checkbutton(
            sidebar,
            text="Modo offline (datos sintéticos)",
            variable=self.synthetic_var,
            style="TCheckbutton",
        ).pack(anchor="w", pady=2)
        ttk.Checkbutton(
            sidebar,
            text="Forzar reentrenamiento (ignorar caché)",
            variable=self.retrain_var,
            style="TCheckbutton",
        ).pack(anchor="w", pady=(2, 10))

        self.run_btn = ttk.Button(
            sidebar,
            text="Predecir Seleccionadas",
            style="Accent.TButton",
            command=self._on_run_clicked,
        )
        self.run_btn.pack(fill="x", pady=(0, 6))

        self.export_btn = ttk.Button(
            sidebar,
            text="Exportar Resultados CSV",
            style="Secondary.TButton",
            command=self._on_export_csv,
            state="disabled",
        )
        self.export_btn.pack(fill="x", pady=(0, 10))

        self.progress = ttk.Progressbar(sidebar, mode="determinate")
        self.progress.pack(fill="x", pady=(2, 6))
        ttk.Label(
            sidebar,
            textvariable=self.status_var,
            style="Panel.TLabel",
            wraplength=272,
            foreground=self.FG_MUTED,
            font=("Segoe UI", 9),
        ).pack(anchor="w", fill="x")

        # Área principal derecha
        main_area = ttk.Frame(body)
        main_area.pack(side="left", fill="both", expand=True)

        # Fila superior de tarjetas KPI (diagnóstico de los 5 módulos)
        cards_frame = ttk.Frame(main_area)
        cards_frame.pack(fill="x", pady=(0, 8))
        self.card_vars: dict[str, tk.StringVar] = {}
        card_specs = [
            ("company", "Empresa Activa"),
            ("last_close", "Último Cierre"),
            ("forecast_end", "Pronóstico Final (q50)"),
            ("safeguard", "M1 Salvaguarda"),
            ("signals", "M2 P(Alza) / M3 Patrón"),
            ("regime", "M4 Régimen / M5 Riesgo"),
        ]
        for idx, (key, title) in enumerate(card_specs):
            card = ttk.Frame(cards_frame, style="Card.TFrame", padding=(10, 8))
            card.grid(row=0, column=idx, sticky="nsew", padx=(0 if idx == 0 else 6, 0))
            cards_frame.columnconfigure(idx, weight=1)
            ttk.Label(card, text=title, style="CardTitle.TLabel").pack(anchor="w")
            val_var = tk.StringVar(value="—")
            self.card_vars[key] = val_var
            ttk.Label(card, textvariable=val_var, style="CardVal.TLabel").pack(anchor="w", pady=(2, 0))

        # Tabla resumen multi-empresa
        summary_box = ttk.Frame(main_area, style="Panel.TFrame", padding=8)
        summary_box.pack(fill="x", pady=(0, 8))
        ttk.Label(
            summary_box,
            text="Resumen Multi-Empresa (haz clic en una fila para inspeccionar su gráfica y proyección diaria)",
            style="Section.TLabel",
        ).pack(anchor="w", pady=(0, 4))

        sum_cols = ("ticker", "name", "last_close", "pred_1d", "pred_h", "ret_h", "band_h", "m1_safe", "m2_prob", "m3_pat")
        self.summary_tree = ttk.Treeview(summary_box, columns=sum_cols, show="headings", height=5)
        headings = {
            "ticker": ("Ticker", 65),
            "name": ("Empresa", 150),
            "last_close": ("Cierre Base", 90),
            "pred_1d": ("Día +1 (q50)", 95),
            "pred_h": ("Día +H (q50)", 95),
            "ret_h": ("Var. H días", 85),
            "band_h": ("Banda [q10, q90]", 150),
            "m1_safe": ("M1 Salvaguarda", 105),
            "m2_prob": ("M2 P(Alza)", 80),
            "m3_pat": ("M3 Hopfield", 130),
        }
        for col, (label, width) in headings.items():
            self.summary_tree.heading(col, text=label)
            self.summary_tree.column(col, width=width, anchor="center" if col != "name" else "w")
        self.summary_tree.pack(fill="x")
        self.summary_tree.bind("<<TreeviewSelect>>", self._on_summary_row_selected)

        # Panel inferior dividido: Gráfica (izquierda) + Tabla día por día (derecha)
        bottom_split = ttk.Frame(main_area)
        bottom_split.pack(fill="both", expand=True)

        chart_panel = ttk.Frame(bottom_split, style="Panel.TFrame", padding=8)
        chart_panel.pack(side="left", fill="both", expand=True, padx=(0, 8))

        self.fig = Figure(figsize=(7.2, 4.4), dpi=100, facecolor=self.BG_PANEL)
        self.ax = self.fig.add_subplot(111)
        self._style_empty_chart()
        self.canvas = FigureCanvasTkAgg(self.fig, master=chart_panel)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

        detail_panel = ttk.Frame(bottom_split, style="Panel.TFrame", padding=8, width=395)
        detail_panel.pack(side="right", fill="y")
        detail_panel.pack_propagate(False)

        ttk.Label(detail_panel, text="Pronóstico Día a Día", style="Section.TLabel").pack(anchor="w", pady=(0, 6))
        day_cols = ("day", "date", "q10", "q50", "q90", "pct")
        self.detail_tree = ttk.Treeview(detail_panel, columns=day_cols, show="headings", height=12)
        day_heads = {
            "day": ("Día", 40),
            "date": ("Fecha", 88),
            "q10": ("q10", 65),
            "q50": ("Mediana", 72),
            "q90": ("q90", 65),
            "pct": ("Var %", 60),
        }
        for col, (label, width) in day_heads.items():
            self.detail_tree.heading(col, text=label)
            self.detail_tree.column(col, width=width, anchor="center")
        self.detail_tree.pack(fill="both", expand=True)

        self.extra_info_var = tk.StringVar(value="Sin diagnósticos todavía.")
        ttk.Label(
            detail_panel,
            textvariable=self.extra_info_var,
            style="Panel.TLabel",
            foreground=self.FG_MUTED,
            wraplength=370,
            font=("Segoe UI", 9),
        ).pack(anchor="w", pady=(8, 0))

    def _style_empty_chart(self) -> None:
        self.fig.clear()
        self.ax = self.fig.add_subplot(111)
        self.ax.set_facecolor(self.BG_DARK)
        self.ax.tick_params(colors=self.FG_MUTED)
        for spine in self.ax.spines.values():
            spine.set_color("#334155")
        self.ax.set_title("Selecciona empresas y ejecuta la predicción", color=self.FG_TEXT, fontsize=11)
        self.ax.grid(color="#334155", alpha=0.4, linestyle="--")

    def _select_all(self) -> None:
        for var in self.company_vars.values():
            var.set(True)

    def _select_top3(self) -> None:
        for t, var in self.company_vars.items():
            var.set(t in DEFAULT_SELECTED)

    def _clear_all(self) -> None:
        for var in self.company_vars.values():
            var.set(False)

    def _on_run_clicked(self) -> None:
        if self._worker_thread is not None and self._worker_thread.is_alive():
            return

        checked = [t for t, v in self.company_vars.items() if v.get()]
        targets = parse_company_selection(checked, self.custom_tickers_var.get())
        if not targets:
            messagebox.showwarning("Sin empresas", "Marca al menos una empresa o escribe un ticker.")
            return

        cfg = AlphaPulseConfig()
        cfg.data.period = self.period_var.get()
        cfg.data.forecast_horizon = int(self.horizon_var.get())
        cfg.transformer.epochs = int(self.epochs_var.get())

        universe = list(dict.fromkeys(["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "SPY"] + [t for t, _ in targets]))
        use_synthetic = bool(self.synthetic_var.get())
        run_wf = bool(self.walk_forward_var.get())
        force_retrain = bool(self.retrain_var.get())

        self._results.clear()
        for item in self.summary_tree.get_children():
            self.summary_tree.delete(item)
        for item in self.detail_tree.get_children():
            self.detail_tree.delete(item)

        self.run_btn.configure(state="disabled")
        self.export_btn.configure(state="disabled")
        self.progress["maximum"] = len(targets)
        self.progress["value"] = 0
        self.status_var.set(f"Iniciando predicción para {len(targets)} empresa(s)...")

        self._worker_thread = threading.Thread(
            target=self._worker_predict_batch,
            args=(targets, cfg, universe, use_synthetic, run_wf, force_retrain),
            daemon=True,
        )
        self._worker_thread.start()

    def _worker_predict_batch(
        self,
        targets: list[tuple[str, str]],
        cfg: AlphaPulseConfig,
        universe: list[str],
        use_synthetic: bool,
        run_wf: bool,
        force_retrain: bool,
    ) -> None:
        total = len(targets)
        preloaded_raw: pd.DataFrame | None = None
        if not use_synthetic and total > 1:
            self._event_queue.put(("status", f"Descargando histórico compartido para {total} empresas..."))
            try:
                all_tickers = [*universe, *cfg.data.macro_tickers]
                preloaded_raw = YFinanceMarketLoader.download_raw_ohlcv(
                    all_tickers,
                    period=cfg.data.period,
                    interval=cfg.data.interval,
                )
            except Exception:
                preloaded_raw = None

        for idx, (ticker, name) in enumerate(targets, start=1):
            self._event_queue.put(("status", f"[{idx}/{total}] Procesando {ticker}..."))
            try:
                res = run_single_company_forecast(
                    ticker=ticker,
                    company_name=name,
                    base_config=cfg,
                    universe_tickers=universe,
                    use_synthetic=use_synthetic,
                    run_walk_forward=run_wf,
                    preloaded_raw=preloaded_raw,
                    force_retrain=force_retrain,
                )
                self._event_queue.put(("company_done", (idx, res)))
            except Exception as exc:
                self._event_queue.put(("company_error", (idx, ticker, str(exc))))
        self._event_queue.put(("batch_finished", total))

    def _poll_events(self) -> None:
        try:
            while True:
                kind, payload = self._event_queue.get_nowait()
                if kind == "status":
                    self.status_var.set(str(payload))
                elif kind == "company_done":
                    idx, res = payload
                    self.progress["value"] = idx
                    self._results[res.ticker] = res
                    self._insert_summary_row(res)
                    if self._active_ticker is None:
                        self._display_company(res.ticker)
                elif kind == "company_error":
                    idx, ticker, err = payload
                    self.progress["value"] = idx
                    self.status_var.set(f"Error en {ticker}: {err}")
                elif kind == "batch_finished":
                    self.run_btn.configure(state="normal")
                    if self._results:
                        self.export_btn.configure(state="normal")
                    self.status_var.set(f"Completado: {len(self._results)}/{payload} empresa(s) pronosticadas.")
        except queue.Empty:
            pass
        finally:
            self.root.after(150, self._poll_events)

    def _insert_summary_row(self, res: CompanyPredictionResult) -> None:
        f = res.forecast_df
        d = res.diagnostics
        p1 = float(f["price_q50"].iloc[0])
        ph = float(f["price_q50"].iloc[-1])
        ret_h = float(f["cum_return_q50_pct"].iloc[-1])
        q10_h = float(f["price_q10"].iloc[-1])
        q90_h = float(f["price_q90"].iloc[-1])
        safe_txt = "SEGURO" if d.safeguard_passed else "BLOQUEO"

        self.summary_tree.insert(
            "",
            "end",
            iid=res.ticker,
            values=(
                res.ticker,
                res.company_name,
                f"${d.last_close:.2f}",
                f"${p1:.2f}",
                f"${ph:.2f}",
                f"{ret_h:+.2f}%",
                f"[${q10_h:.2f}, ${q90_h:.2f}]",
                safe_txt,
                f"{d.baseline_direction_prob:.2f}",
                d.hopfield_pattern,
            ),
        )

    def _on_summary_row_selected(self, _event: Any) -> None:
        sel = self.summary_tree.selection()
        if sel:
            ticker = sel[0]
            if ticker in self._results:
                self._display_company(ticker)

    def _display_company(self, ticker: str) -> None:
        res = self._results[ticker]
        self._active_ticker = ticker
        if ticker in self.summary_tree.get_children():
            self.summary_tree.selection_set(ticker)

        d = res.diagnostics
        f = res.forecast_df
        ph = float(f["price_q50"].iloc[-1])
        ret_h = float(f["cum_return_q50_pct"].iloc[-1])
        horizon = len(f)

        mode_label = "caché" if res.from_cache else "entrenado"
        self.card_vars["company"].set(f"{res.ticker} ({res.source} | {mode_label})")
        self.card_vars["last_close"].set(f"${d.last_close:.2f}")
        self.card_vars["forecast_end"].set(f"${ph:.2f} ({ret_h:+.2f}% en {horizon}d)")
        self.card_vars["safeguard"].set("SEGURO (1.0)" if d.safeguard_passed else "BLOQUEO (z1=1)")
        self.card_vars["signals"].set(f"{d.baseline_direction_prob:.2f} | {d.hopfield_pattern}")
        self.card_vars["regime"].set(f"Reg {d.fuzzy_art_regime} | MSE {d.systemic_risk_mse:.3f}")

        # Tabla detalle día a día
        for item in self.detail_tree.get_children():
            self.detail_tree.delete(item)
        for _, row in f.iterrows():
            date_str = pd.Timestamp(row["date"]).strftime("%Y-%m-%d")
            self.detail_tree.insert(
                "",
                "end",
                values=(
                    f"+{int(row['horizon_day'])}",
                    date_str,
                    f"${row['price_q10']:.2f}",
                    f"${row['price_q50']:.2f}",
                    f"${row['price_q90']:.2f}",
                    f"{row['cum_return_q50_pct']:+.2f}%",
                ),
            )

        wf_line = ""
        if res.wf_report is not None:
            pm = res.wf_report["overall_predictive"]
            fm = res.wf_report["overall_financial"]
            wf_line = (
                f"\nWalk-Forward ({res.wf_report['n_folds']} folds): "
                f"MAPE={pm['mape_percent']:.2f}%, DirAcc={pm['directional_accuracy']:.2%}, "
                f"Cob={pm['interval_coverage']:.1%}, Sharpe={fm['sharpe_ratio']:.2f}"
            )

        self.extra_info_var.set(
            f"Portafolio SOM M4: {', '.join(d.som_diversified_tickers)} | "
            f"IV 30d RBF M3: {d.rbf_implied_vol:.3f} | "
            f"Sentimiento noticias M5: {d.sentiment_score:+.3f}"
            + wf_line
        )

        self._render_chart(res)

    def _render_chart(self, res: CompanyPredictionResult) -> None:
        self.fig.clear()
        has_wf = res.wf_report is not None
        ax0 = self.fig.add_subplot(211 if has_wf else 111)
        ax0.set_facecolor(self.BG_DARK)
        ax0.tick_params(colors=self.FG_MUTED, labelsize=8)
        for spine in ax0.spines.values():
            spine.set_color("#334155")

        tail_n = min(60, len(res.history_close))
        h_dates = res.history_dates[-tail_n:]
        h_close = res.history_close[-tail_n:]
        f = res.forecast_df

        ax0.plot(h_dates, h_close, label=f"Histórico {res.ticker}", color=self.ACCENT, linewidth=2)
        ax0.plot(
            [h_dates[-1], *f["date"]],
            [h_close[-1], *f["price_q50"]],
            label="Pronóstico Transformer (Mediana q50)",
            color=self.GREEN if float(f["cum_return_q50_pct"].iloc[-1]) >= 0 else self.AMBER,
            marker="o",
            markersize=4,
            linewidth=2,
        )
        ax0.fill_between(
            f["date"],
            f["price_q10"],
            f["price_q90"],
            color="#38bdf8",
            alpha=0.22,
            label="Banda Cuantílica [q10, q90]",
        )
        ax0.set_title(
            f"{res.company_name} ({res.ticker}) — Próximos {len(f)} días hábiles",
            color=self.FG_TEXT,
            fontsize=11,
            fontweight="bold",
        )
        ax0.set_ylabel("Precio (USD)", color=self.FG_MUTED, fontsize=9)
        ax0.grid(color="#334155", alpha=0.45, linestyle="--")
        ax0.legend(facecolor=self.BG_PANEL, edgecolor="#334155", labelcolor=self.FG_TEXT, fontsize=8)

        if has_wf and res.wf_report is not None:
            ax1 = self.fig.add_subplot(212)
            ax1.set_facecolor(self.BG_DARK)
            ax1.tick_params(colors=self.FG_MUTED, labelsize=8)
            for spine in ax1.spines.values():
                spine.set_color("#334155")
            oos_dates = res.wf_report["oos_dates"]
            actual_1d = res.wf_report["oos_actual_prices"][:, 0]
            pred_1d = res.wf_report["oos_pred_prices_q"][:, 0, 1]
            ax1.plot(oos_dates, actual_1d, label="Real (t+1)", color=self.GREEN, linewidth=1.4)
            ax1.plot(oos_dates, pred_1d, label="Walk-Forward (t+1)", color=self.AMBER, linestyle="--", linewidth=1.3)
            ax1.set_title("Validación Walk-Forward Fuera de Muestra (t+1)", color=self.FG_TEXT, fontsize=10)
            ax1.set_ylabel("Precio (USD)", color=self.FG_MUTED, fontsize=9)
            ax1.grid(color="#334155", alpha=0.45, linestyle="--")
            ax1.legend(facecolor=self.BG_PANEL, edgecolor="#334155", labelcolor=self.FG_TEXT, fontsize=8)

        self.fig.tight_layout()
        self.canvas.draw_idle()

    def _on_export_csv(self) -> None:
        if not self._results:
            return
        save_path = filedialog.asksaveasfilename(
            title="Guardar pronósticos multi-empresa",
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv")],
            initialfile="alphapulse_multi_forecast.csv",
        )
        if not save_path:
            return

        frames = []
        for ticker, res in self._results.items():
            df_part = res.forecast_df.copy()
            df_part.insert(0, "company_name", res.company_name)
            df_part.insert(0, "ticker", ticker)
            df_part["last_close"] = res.diagnostics.last_close
            df_part["safeguard_passed"] = res.diagnostics.safeguard_passed
            df_part["hopfield_pattern"] = res.diagnostics.hopfield_pattern
            frames.append(df_part)

        out_df = pd.concat(frames, ignore_index=True)
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        out_df.to_csv(save_path, index=False)
        self.status_var.set(f"CSV exportado en: {save_path}")


def launch_gui() -> None:
    root = tk.Tk()
    AlphaPulseGUI(root)
    root.mainloop()


if __name__ == "__main__":
    launch_gui()
