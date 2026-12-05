"""Validación cronológica estricta (Walk-Forward Validation) sin lookahead bias."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from alphapulse.config import AlphaPulseConfig
from alphapulse.core.base import MarketBundle
from alphapulse.data.features import FeatureDataset
from alphapulse.evaluation.metrics import compute_financial_metrics, compute_predictive_metrics
from alphapulse.modules import (
    BaselineTrendModule,
    PatternsVolatilityModule,
    SafeguardModule,
    UnsupervisedRegimeModule,
)
from alphapulse.modules.transformer_core import (
    MultimodalTransformerModule,
    TreeStructuredSentimentEncoder,
)


@dataclass
class WalkForwardFoldResult:
    fold_id: int
    train_end_date: pd.Timestamp
    test_start_date: pd.Timestamp
    test_end_date: pd.Timestamp
    n_test_samples: int
    predictive_metrics: dict[str, float]
    financial_metrics: dict[str, float]
    baseline_perceptron_acc: float
    baseline_mlp_acc: float
    rnn_1d_rmse: float


def build_auxiliary_context_matrix(
    sample_dates: pd.DatetimeIndex,
    features_df: pd.DataFrame,
    close_series: pd.Series,
    baseline_out: dict[str, Any],
    patterns_mod: PatternsVolatilityModule,
    unsup_out: dict[str, Any],
    sentiment_score: float,
    hopfield_similarities: np.ndarray | None = None,
) -> np.ndarray:
    """Construye matriz causal X_aux (N_samples, 5) combinando Módulos 2, 3, 4 y Sentimiento."""
    date_to_pos = {d: i for i, d in enumerate(features_df.index)}
    mlp_probs = baseline_out["mlp_prob"]
    regimes = unsup_out["regimes"]
    n_reg = max(int(unsup_out.get("n_regimes", 1)), 1)
    rbf_iv = float(patterns_mod.rbf.predict(np.array([[1.0, 30.0]]))["atm_30d_iv"])

    sample_idx = np.fromiter((date_to_pos[d] for d in sample_dates), dtype=np.int64, count=len(sample_dates))
    if hopfield_similarities is None:
        close_vals = close_series.to_numpy(dtype=np.float64)
        hop_sims = np.empty(len(sample_idx), dtype=np.float32)
        for i, idx in enumerate(sample_idx):
            start_hop = max(0, int(idx) - 23)
            hop_sims[i] = float(patterns_mod.hopfield.predict(close_vals[start_hop : int(idx) + 1])["similarity"])
    else:
        hop_sims = np.asarray(hopfield_similarities, dtype=np.float32)

    X_aux = np.column_stack(
        [
            np.asarray(mlp_probs[sample_idx], dtype=np.float32),
            hop_sims,
            np.full(len(sample_idx), rbf_iv, dtype=np.float32),
            np.asarray(regimes[sample_idx] / max(n_reg - 1, 1), dtype=np.float32),
            np.full(len(sample_idx), float(sentiment_score), dtype=np.float32),
        ]
    )
    return X_aux.astype(np.float32, copy=False)


class WalkForwardValidator:
    """Orquestador de evaluación walk-forward con embargo de horizonte H."""

    def __init__(self, config: AlphaPulseConfig) -> None:
        self.config = config

    def generate_folds(self, n_samples: int, horizon: int) -> list[tuple[slice, slice, slice]]:
        wf = self.config.walk_forward
        embargo = horizon
        folds: list[tuple[slice, slice, slice]] = []

        train_end = wf.min_train_size
        while True:
            val_start = train_end + embargo
            val_end = val_start + wf.val_size
            test_start = val_end + embargo
            test_end = test_start + wf.test_size
            if test_end > n_samples:
                break
            train_start = 0 if wf.expanding else max(0, train_end - wf.min_train_size)
            folds.append((slice(train_start, train_end), slice(val_start, val_end), slice(test_start, test_end)))
            train_end += wf.step_size

        # Si el histórico es corto, crea al menos 1 fold proporcional respetando el embargo
        if not folds:
            usable = n_samples - 2 * embargo
            if usable < 40:
                raise ValueError(
                    f"Muestras insuficientes ({n_samples}) para walk-forward con embargo={embargo}."
                )
            tr_end = int(n_samples * 0.65)
            va_start = tr_end + embargo
            va_end = min(va_start + max(int(n_samples * 0.15), 10), n_samples - embargo - 10)
            te_start = va_end + embargo
            folds.append((slice(0, tr_end), slice(va_start, va_end), slice(te_start, n_samples)))

        return folds

    def run(self, bundle: MarketBundle, dataset: FeatureDataset) -> dict[str, Any]:
        n_samples = len(dataset.sample_dates)
        folds = self.generate_folds(n_samples, self.config.data.forecast_horizon)
        sentiment_enc = TreeStructuredSentimentEncoder()
        sentiment_score = sentiment_enc.score_news(bundle.news_items)

        fold_results: list[WalkForwardFoldResult] = []
        all_actual_p: list[np.ndarray] = []
        all_pred_p: list[np.ndarray] = []
        all_actual_r: list[np.ndarray] = []
        all_pred_r: list[np.ndarray] = []
        all_safe: list[np.ndarray] = []
        all_dates: list[pd.Timestamp] = []

        close_series = pd.Series(dataset.close_prices, index=dataset.dates)

        # Hopfield usa prototipos fijos sobre la ventana causal local; se precalcula una vez
        from alphapulse.modules.patterns_vol import HopfieldAssociativeMemory

        shared_hopfield = HopfieldAssociativeMemory().fit()
        full_date_to_pos = {d: i for i, d in enumerate(dataset.features_df.index)}
        close_vals_all = dataset.close_prices
        precomputed_hop_sims = np.empty(len(dataset.sample_dates), dtype=np.float32)
        for i, d in enumerate(dataset.sample_dates):
            idx = full_date_to_pos[d]
            start_hop = max(0, idx - 23)
            precomputed_hop_sims[i] = float(
                shared_hopfield.predict(close_vals_all[start_hop : idx + 1])["similarity"]
            )

        for fold_id, (tr_sl, va_sl, te_sl) in enumerate(folds, start=1):
            tr_dates = dataset.sample_dates[tr_sl]
            va_dates = dataset.sample_dates[va_sl]
            te_dates = dataset.sample_dates[te_sl]

            tr_cutoff = tr_dates[-1]
            va_cutoff = va_dates[-1]
            te_cutoff = te_dates[-1]

            feat_tr = dataset.features_df.loc[:tr_cutoff]
            feat_up_to_test = dataset.features_df.loc[:te_cutoff]
            univ_tr = dataset.universe_returns.loc[:tr_cutoff]
            univ_up_to_test = dataset.universe_returns.loc[:te_cutoff]

            # 1) Entrenar Módulos 1–4 estrictamente sobre feat_tr / univ_tr
            m1 = SafeguardModule(self.config.safeguard).fit(feat_tr)
            m2 = BaselineTrendModule(epochs=15, seed=self.config.seed).fit(feat_tr)
            m3 = PatternsVolatilityModule(seed=self.config.seed).fit(
                {
                    "options_surface": bundle.options_surface,
                    "train_log_returns": feat_tr["log_ret_1d"].to_numpy(),
                    "X_windows": dataset.X_windows[tr_sl],
                    "y_1d_returns": dataset.y_cum_log_returns[tr_sl, 0],
                }
            )
            m4 = UnsupervisedRegimeModule(seed=self.config.seed).fit(
                {
                    "universe_returns": univ_tr,
                    "features_df": feat_tr,
                    "target_ticker": bundle.target_ticker,
                }
            )

            # 2) Inferencia causal de Módulos 1–4 hasta test cutoff (sin re-entrenar)
            m1_out = m1.predict(feat_up_to_test)
            m2_out = m2.predict(feat_up_to_test)
            m4_out = m4.predict({"universe_returns": univ_up_to_test, "features_df": feat_up_to_test})

            # Alineación por fecha de cada muestra (tr, va, te)
            def _slice_univ(dates_idx: pd.DatetimeIndex) -> np.ndarray:
                return dataset.universe_returns.loc[dates_idx].to_numpy(dtype=np.float32)

            X_aux_all = build_auxiliary_context_matrix(
                sample_dates=dataset.sample_dates[: te_sl.stop],
                features_df=feat_up_to_test,
                close_series=close_series.loc[:te_cutoff],
                baseline_out=m2_out,
                patterns_mod=m3,
                unsup_out=m4_out,
                sentiment_score=sentiment_score,
                hopfield_similarities=precomputed_hop_sims[: te_sl.stop],
            )

            # 3) Entrenar Módulo 5 (Transformer Multimodal) en train, Early Stopping en val
            m5 = MultimodalTransformerModule(
                config=self.config.transformer,
                seed=self.config.seed,
                device=self.config.device,
            )
            m5.fit(
                {
                    "X_windows": dataset.X_windows[tr_sl],
                    "X_universe": _slice_univ(tr_dates),
                    "X_aux": X_aux_all[tr_sl],
                    "y_cum_log_returns": dataset.y_cum_log_returns[tr_sl],
                },
                val_data={
                    "X_windows": dataset.X_windows[va_sl],
                    "X_universe": _slice_univ(va_dates),
                    "X_aux": X_aux_all[va_sl],
                    "y_cum_log_returns": dataset.y_cum_log_returns[va_sl],
                },
            )

            pred_te = m5.predict(
                {
                    "X_windows": dataset.X_windows[te_sl],
                    "X_universe": _slice_univ(te_dates),
                    "X_aux": X_aux_all[te_sl],
                    "base_close": dataset.sample_base_close[te_sl],
                }
            )

            actual_p = dataset.sample_future_prices[te_sl]
            actual_r = dataset.y_cum_log_returns[te_sl]
            pred_p = pred_te["predicted_prices_q"]
            pred_r = pred_te["predicted_returns_q"]

            date_pos = {d: i for i, d in enumerate(feat_up_to_test.index)}
            te_feat_idx = [date_pos[d] for d in te_dates]
            te_safe = m1_out["passed_mask"][te_feat_idx]

            p_metrics = compute_predictive_metrics(actual_p, pred_p, actual_r, pred_r)
            med_idx = pred_r.shape[-1] // 2
            f_metrics = compute_financial_metrics(
                realized_1d_log_returns=actual_r[:, 0],
                predicted_1d_log_returns=pred_r[:, 0, med_idx],
                safeguard_passed=te_safe,
                transaction_cost_bps=self.config.walk_forward.transaction_cost_bps,
            )

            # Métricas comparativas de Módulos 2 y 3 en el mismo bloque de test
            true_dir_te = (actual_r[:, 0] > 0.0).astype(int)
            perc_acc = float(np.mean(m2_out["perceptron_pred"][te_feat_idx] == true_dir_te))
            mlp_acc = float(np.mean(m2_out["mlp_pred"][te_feat_idx] == true_dir_te))

            rnn_pred_1d = m3.recurrent_mlp.predict(dataset.X_windows[te_sl])
            rnn_pred_price = dataset.sample_base_close[te_sl] * np.exp(rnn_pred_1d)
            rnn_1d_rmse = float(np.sqrt(np.mean((rnn_pred_price - actual_p[:, 0]) ** 2)))

            fold_results.append(
                WalkForwardFoldResult(
                    fold_id=fold_id,
                    train_end_date=tr_cutoff,
                    test_start_date=te_dates[0],
                    test_end_date=te_cutoff,
                    n_test_samples=len(te_dates),
                    predictive_metrics=p_metrics,
                    financial_metrics=f_metrics,
                    baseline_perceptron_acc=perc_acc,
                    baseline_mlp_acc=mlp_acc,
                    rnn_1d_rmse=rnn_1d_rmse,
                )
            )

            all_actual_p.append(actual_p)
            all_pred_p.append(pred_p)
            all_actual_r.append(actual_r)
            all_pred_r.append(pred_r)
            all_safe.append(te_safe)
            all_dates.extend(list(te_dates))

        agg_actual_p = np.concatenate(all_actual_p, axis=0)
        agg_pred_p = np.concatenate(all_pred_p, axis=0)
        agg_actual_r = np.concatenate(all_actual_r, axis=0)
        agg_pred_r = np.concatenate(all_pred_r, axis=0)
        agg_safe = np.concatenate(all_safe, axis=0)

        med_idx = agg_pred_r.shape[-1] // 2
        overall_pred = compute_predictive_metrics(agg_actual_p, agg_pred_p, agg_actual_r, agg_pred_r)
        overall_fin = compute_financial_metrics(
            realized_1d_log_returns=agg_actual_r[:, 0],
            predicted_1d_log_returns=agg_pred_r[:, 0, med_idx],
            safeguard_passed=agg_safe,
            transaction_cost_bps=self.config.walk_forward.transaction_cost_bps,
        )

        return {
            "n_folds": len(fold_results),
            "folds": fold_results,
            "overall_predictive": overall_pred,
            "overall_financial": overall_fin,
            "oos_dates": pd.DatetimeIndex(all_dates),
            "oos_actual_prices": agg_actual_p,
            "oos_pred_prices_q": agg_pred_p,
            "oos_safeguard_passed": agg_safe,
        }
