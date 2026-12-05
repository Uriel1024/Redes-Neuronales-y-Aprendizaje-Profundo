"""Módulo 5: Núcleo Predictivo Profundo Multimodal con Transformer (Unidad V).

Combina:
1. Autoencoder Profundo para riesgo sistémico sobre retornos del universo de activos.
2. CNN 2D sobre Campos Angulares de Gramian (GASF) de las trayectorias recientes.
3. Analizador Recursivo (Tree-structured) de sentimiento corporativo sobre noticias yfinance.
4. Pre-LN Temporal Transformer Encoder + Horizon Cross-Attention Decoder
   con cabeza cuantílica multi-horizonte (Pinball Loss + Huber Loss) para
   predecir retornos logarítmicos acumulados y reconstruir precios futuros P_{t+1..t+H}.
"""

from __future__ import annotations

import math
import os
import re
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from alphapulse.config import TransformerConfig
from alphapulse.core.base import AlphaPulseModule
from alphapulse.core.scalers import TemporalStandardScaler


def resolve_device(device_pref: str = "auto") -> torch.device:
    if device_pref == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device_pref)
    if dev.type == "cpu":
        # Evita contención de hilos OpenMP/MKL en tensores pequeños
        target_threads = min(2, os.cpu_count() or 1)
        if torch.get_num_threads() > target_threads:
            torch.set_num_threads(target_threads)
    return dev


class TreeStructuredSentimentEncoder:
    """Codificador recursivo sintáctico-léxico (Tree-structured) para titulares financieros.

    Construye un árbol binario de constituyentes por cláusulas/palabras y propaga
    representaciones vectoriales [polaridad, intensidad, incertidumbre] desde las hojas
    hacia la raíz aplicando composición no lineal (negación y modificadores).
    """

    POSITIVE_WORDS = {
        "beat": 0.85,
        "beats": 0.85,
        "growth": 0.75,
        "strong": 0.70,
        "surge": 0.90,
        "surges": 0.90,
        "gain": 0.65,
        "gains": 0.65,
        "profit": 0.70,
        "upgrade": 0.85,
        "bullish": 0.80,
        "positive": 0.65,
        "resilient": 0.60,
        "outperform": 0.80,
        "record": 0.75,
        "rally": 0.80,
        "solidly": 0.60,
        "ai": 0.35,
        "expansion": 0.65,
        "dividend": 0.45,
    }
    NEGATIVE_WORDS = {
        "miss": -0.85,
        "misses": -0.85,
        "drop": -0.70,
        "drops": -0.70,
        "fall": -0.65,
        "falls": -0.65,
        "loss": -0.80,
        "losses": -0.80,
        "downgrade": -0.85,
        "bearish": -0.80,
        "weak": -0.70,
        "decline": -0.70,
        "plunge": -0.95,
        "risk": -0.45,
        "lawsuit": -0.75,
        "investigation": -0.80,
        "fraud": -0.95,
        "bankruptcy": -1.0,
        "default": -0.95,
        "cut": -0.55,
        "layoff": -0.65,
        "recession": -0.80,
        "warning": -0.70,
    }
    NEGATIONS = {"not", "no", "never", "neither", "without", "less", "hardly"}
    INTENSIFIERS = {"very": 1.35, "strongly": 1.35, "sharply": 1.4, "significantly": 1.3, "slightly": 0.6}

    def _leaf_vector(self, token: str) -> np.ndarray:
        if token in self.POSITIVE_WORDS:
            return np.array([self.POSITIVE_WORDS[token], 1.0, 0.0], dtype=np.float32)
        if token in self.NEGATIVE_WORDS:
            return np.array([self.NEGATIVE_WORDS[token], 1.0, 0.0], dtype=np.float32)
        if token in self.NEGATIONS:
            return np.array([0.0, 0.0, 1.0], dtype=np.float32)  # flag de negación
        if token in self.INTENSIFIERS:
            return np.array([0.0, self.INTENSIFIERS[token], 0.0], dtype=np.float32)
        return np.array([0.0, 0.25, 0.0], dtype=np.float32)

    def _compose(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        """Composición recursiva de nodos hijo -> nodo padre en el árbol sintáctico."""
        # Si alguno porta bandera de negación (>0.5), invierte y atenúa la polaridad del hermano
        if left[2] > 0.5 and abs(right[0]) > 1e-5:
            pol = -0.8 * right[0]
            inten = max(left[1], right[1])
            return np.array([np.tanh(pol), inten, 0.0], dtype=np.float32)
        if right[2] > 0.5 and abs(left[0]) > 1e-5:
            pol = -0.8 * left[0]
            inten = max(left[1], right[1])
            return np.array([np.tanh(pol), inten, 0.0], dtype=np.float32)

        w_l = max(float(left[1]), 0.1)
        w_r = max(float(right[1]), 0.1)
        # Cuando un hijo es intensificador neutro, escala al otro
        if abs(left[0]) < 1e-5 and left[1] > 0.5:
            pol = right[0] * left[1]
        elif abs(right[0]) < 1e-5 and right[1] > 0.5:
            pol = left[0] * right[1]
        else:
            pol = (w_l * left[0] + w_r * right[0]) / (w_l + w_r)
        return np.array([float(np.tanh(pol * 1.25)), float(min(max(w_l, w_r), 1.5)), 0.0], dtype=np.float32)

    def _reduce_tree(self, nodes: list[np.ndarray]) -> np.ndarray:
        if not nodes:
            return np.zeros(3, dtype=np.float32)
        if len(nodes) == 1:
            return nodes[0]
        mid = len(nodes) // 2
        left_vec = self._reduce_tree(nodes[:mid])
        right_vec = self._reduce_tree(nodes[mid:])
        return self._compose(left_vec, right_vec)

    def score_text(self, text: str) -> float:
        clauses = [c.strip() for c in re.split(r"[.;,:!?]+", text.lower()) if c.strip()]
        if not clauses:
            return 0.0
        clause_roots: list[np.ndarray] = []
        for clause in clauses:
            tokens = re.findall(r"[a-z]+", clause)
            if not tokens:
                continue
            leaves = [self._leaf_vector(tok) for tok in tokens]
            clause_roots.append(self._reduce_tree(leaves))
        if not clause_roots:
            return 0.0
        doc_root = self._reduce_tree(clause_roots)
        return float(np.clip(doc_root[0], -1.0, 1.0))

    def score_news(self, news_items: list[dict[str, Any]] | None) -> float:
        if not news_items:
            return 0.0
        scores = [
            self.score_text(f"{item.get('title', '')}. {item.get('summary', '')}")
            for item in news_items
        ]
        return float(np.clip(np.mean(scores), -1.0, 1.0)) if scores else 0.0


class DeepMarketAutoencoder(nn.Module):
    """Autoencoder Profundo para comprimir el estado transversal del mercado y medir riesgo sistémico."""

    def __init__(self, n_assets: int, latent_dim: int = 8, dropout: float = 0.15) -> None:
        super().__init__()
        hidden = max(16, min(64, n_assets * 4))
        self.encoder = nn.Sequential(
            nn.Linear(n_assets, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, n_assets),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self.encoder(x)
        recon = self.decoder(z)
        mse_per_sample = torch.mean((recon - x) ** 2, dim=-1, keepdim=True)
        return z, recon, mse_per_sample


def compute_gasf_tensor(seq: torch.Tensor, gaf_size: int = 24) -> torch.Tensor:
    """Transforma secuencias (B, L) en imágenes Gramian Angular Summation Field (B, 1, S, S).

    Fórmula exacta:
        GASF_{i,j} = cos(phi_i + phi_j) = x_tilde_i * x_tilde_j - sqrt(1 - x_tilde_i^2) * sqrt(1 - x_tilde_j^2)
    """
    # Reescalar temporalmente a longitud gaf_size mediante interpolación lineal 1D
    if seq.shape[1] != gaf_size:
        x = F.interpolate(seq.unsqueeze(1), size=gaf_size, mode="linear", align_corners=True).squeeze(1)
    else:
        x = seq

    x_min = x.min(dim=1, keepdim=True).values
    x_max = x.max(dim=1, keepdim=True).values
    span = torch.clamp(x_max - x_min, min=1e-6)
    x_scaled = torch.clamp(2.0 * (x - x_min) / span - 1.0, min=-0.9999, max=0.9999)
    sine = torch.sqrt(torch.clamp(1.0 - x_scaled**2, min=1e-6))

    gasf = torch.bmm(x_scaled.unsqueeze(2), x_scaled.unsqueeze(1)) - torch.bmm(
        sine.unsqueeze(2), sine.unsqueeze(1)
    )
    return gasf.unsqueeze(1)  # (B, 1, S, S)


class GAF2DCNNEncoder(nn.Module):
    """CNN 2D sobre imágenes GASF para extraer simetrías y puntos de inflexión."""

    def __init__(self, latent_dim: int = 16, dropout: float = 0.2) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((2, 2)),
        )
        self.proj = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(32 * 4, latent_dim),
            nn.GELU(),
        )

    def forward(self, gasf: torch.Tensor) -> torch.Tensor:
        return self.proj(self.conv(gasf))


class SinusoidalPositionalEncoding(nn.Module):
    """Codificación posicional sinusoidal para preservar el orden cronológico en el Transformer."""

    def __init__(self, d_model: int, max_len: int = 512) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term[: pe[:, 1::2].shape[1]])
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1), :]


class MultimodalTemporalTransformerNet(nn.Module):
    """Arquitectura Pre-LN Transformer Encoder + Horizon Cross-Attention Decoder."""

    def __init__(
        self,
        num_features: int,
        num_universe_assets: int,
        aux_dim: int,
        horizon: int,
        cfg: TransformerConfig,
    ) -> None:
        super().__init__()
        self.horizon = horizon
        self.gaf_size = cfg.gaf_size
        self.num_quantiles = len(cfg.quantiles)

        self.autoencoder = DeepMarketAutoencoder(
            n_assets=num_universe_assets,
            latent_dim=cfg.ae_latent_dim,
            dropout=cfg.dropout,
        )
        self.gaf_cnn = GAF2DCNNEncoder(latent_dim=cfg.gaf_latent_dim, dropout=cfg.dropout)

        ctx_in_dim = cfg.ae_latent_dim + 1 + cfg.gaf_latent_dim + aux_dim
        self.ctx_proj = nn.Sequential(
            nn.Linear(ctx_in_dim, cfg.d_model),
            nn.LayerNorm(cfg.d_model),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
        )

        self.temporal_proj = nn.Sequential(
            nn.Linear(num_features, cfg.d_model),
            nn.LayerNorm(cfg.d_model),
            nn.Dropout(cfg.dropout),
        )
        self.pos_encoder = SinusoidalPositionalEncoding(d_model=cfg.d_model, max_len=512)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.nhead,
            dim_feedforward=cfg.dim_feedforward,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=cfg.num_encoder_layers,
            enable_nested_tensor=False,
        )
        self.enc_norm = nn.LayerNorm(cfg.d_model)

        # Horizon Cross-Attention Decoder
        self.horizon_queries = nn.Parameter(torch.randn(1, horizon, cfg.d_model) * 0.02)
        self.q_norm = nn.LayerNorm(cfg.d_model)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=cfg.d_model,
            num_heads=cfg.nhead,
            dropout=cfg.dropout,
            batch_first=True,
        )
        self.dec_ffn_norm = nn.LayerNorm(cfg.d_model)
        self.dec_ffn = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.dim_feedforward),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.dim_feedforward, cfg.d_model),
            nn.Dropout(cfg.dropout),
        )
        self.head = nn.Linear(cfg.d_model, self.num_quantiles)

    def forward(
        self,
        x_seq: torch.Tensor,
        x_univ: torch.Tensor,
        x_aux: torch.Tensor,
        gasf: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Retorna (pred_quantiles (B, H, Q), ae_recon (B, M), ae_mse (B, 1))."""
        z_ae, ae_recon, ae_mse = self.autoencoder(x_univ)

        if gasf is None:
            # Canal 0 de x_seq es log_ret_1d; acumulamos trayectoria dentro de la ventana para GASF
            traj = torch.cumsum(x_seq[:, :, 0], dim=1)
            gasf = compute_gasf_tensor(traj, gaf_size=self.gaf_size)
        z_gaf = self.gaf_cnn(gasf)

        ctx_vec = torch.cat([z_ae, ae_mse, z_gaf, x_aux], dim=-1)
        ctx_token = self.ctx_proj(ctx_vec).unsqueeze(1)  # (B, 1, d_model)

        temp_tokens = self.pos_encoder(self.temporal_proj(x_seq))  # (B, L, d_model)
        tokens = torch.cat([ctx_token, temp_tokens], dim=1)  # (B, L+1, d_model)

        memory = self.enc_norm(self.encoder(tokens))

        B = x_seq.size(0)
        queries = self.horizon_queries.expand(B, -1, -1)
        q_normed = self.q_norm(queries)
        attn_out, _ = self.cross_attn(query=q_normed, key=memory, value=memory)
        dec = queries + attn_out
        dec = dec + self.dec_ffn(self.dec_ffn_norm(dec))

        preds = self.head(dec)  # (B, H, Q)
        return preds, ae_recon, ae_mse


def pinball_huber_loss(
    preds: torch.Tensor,
    targets: torch.Tensor,
    quantiles: tuple[float, ...],
    huber_weight: float = 0.5,
) -> torch.Tensor:
    """Combina Pinball Loss multi-cuantil con Huber Loss sobre la mediana."""
    qs = torch.tensor(quantiles, device=preds.device, dtype=preds.dtype).view(1, 1, -1)
    err = targets.unsqueeze(-1) - preds
    total_pinball = torch.maximum(qs * err, (qs - 1.0) * err).mean()

    median_idx = len(quantiles) // 2
    for idx, q in enumerate(quantiles):
        if abs(q - 0.5) < 1e-6:
            median_idx = idx
            break
    huber = F.smooth_l1_loss(preds[:, :, median_idx], targets, beta=0.02)
    return total_pinball + huber_weight * huber


class MultimodalTransformerModule(AlphaPulseModule):
    """Módulo 5 completo con interfaz homogénea (fit, predict, get_state)."""

    def __init__(
        self,
        config: TransformerConfig | None = None,
        seed: int = 42,
        device: str = "auto",
    ) -> None:
        super().__init__(name="Module5_Multimodal_Temporal_Transformer")
        self.config = config or TransformerConfig()
        self.seed = seed
        self.device = resolve_device(device)

        self.seq_scaler = TemporalStandardScaler()
        self.univ_scaler = TemporalStandardScaler()
        self.aux_scaler = TemporalStandardScaler()
        self.sentiment_encoder = TreeStructuredSentimentEncoder()

        self.model_: MultimodalTemporalTransformerNet | None = None
        self.train_history_: dict[str, list[float]] = {"train_loss": [], "val_loss": []}
        self.best_val_loss_: float = float("inf")
        self.last_systemic_mse_: float = 0.0

    def fit(self, data: dict[str, Any], **kwargs: Any) -> "MultimodalTransformerModule":
        """Entrena el Transformer multimodal estrictamente sobre ventanas de entrenamiento."""
        X_seq = np.asarray(data["X_windows"], dtype=np.float32)
        X_univ = np.asarray(data["X_universe"], dtype=np.float32)
        X_aux = np.asarray(data["X_aux"], dtype=np.float32)
        y_ret = np.asarray(data["y_cum_log_returns"], dtype=np.float32)

        if len(X_seq) < 16:
            raise ValueError(f"Se requieren al menos 16 ventanas de entrenamiento; se recibieron {len(X_seq)}.")

        val_data = kwargs.get("val_data")
        if val_data is not None and len(val_data["X_windows"]) >= 4:
            X_tr, U_tr, A_tr, y_tr = X_seq, X_univ, X_aux, y_ret
            X_va = np.asarray(val_data["X_windows"], dtype=np.float32)
            U_va = np.asarray(val_data["X_universe"], dtype=np.float32)
            A_va = np.asarray(val_data["X_aux"], dtype=np.float32)
            y_va = np.asarray(val_data["y_cum_log_returns"], dtype=np.float32)
        else:
            split = max(int(len(X_seq) * 0.85), 8)
            X_tr, X_va = X_seq[:split], X_seq[split:]
            U_tr, U_va = X_univ[:split], X_univ[split:]
            A_tr, A_va = X_aux[:split], X_aux[split:]
            y_tr, y_va = y_ret[:split], y_ret[split:]

        X_tr_s = self.seq_scaler.fit_transform(X_tr)
        U_tr_s = self.univ_scaler.fit_transform(U_tr)
        A_tr_s = self.aux_scaler.fit_transform(A_tr)

        X_va_s = self.seq_scaler.transform(X_va)
        U_va_s = self.univ_scaler.transform(U_va)
        A_va_s = self.aux_scaler.transform(A_va)

        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        self.model_ = MultimodalTemporalTransformerNet(
            num_features=X_tr_s.shape[-1],
            num_universe_assets=U_tr_s.shape[-1],
            aux_dim=A_tr_s.shape[-1],
            horizon=y_tr.shape[-1],
            cfg=self.config,
        ).to(self.device)

        optimizer = torch.optim.AdamW(
            self.model_.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(self.config.epochs, 1), eta_min=1e-5
        )

        x_tr_t = torch.tensor(X_tr_s, dtype=torch.float32, device=self.device)
        u_tr_t = torch.tensor(U_tr_s, dtype=torch.float32, device=self.device)
        a_tr_t = torch.tensor(A_tr_s, dtype=torch.float32, device=self.device)
        y_tr_t = torch.tensor(y_tr, dtype=torch.float32, device=self.device)

        x_va_t = torch.tensor(X_va_s, dtype=torch.float32, device=self.device)
        u_va_t = torch.tensor(U_va_s, dtype=torch.float32, device=self.device)
        a_va_t = torch.tensor(A_va_s, dtype=torch.float32, device=self.device)
        y_va_t = torch.tensor(y_va, dtype=torch.float32, device=self.device)

        # Precalcular GASF una sola vez (los tensores de entrada son estáticos por época)
        with torch.no_grad():
            gasf_tr_t = compute_gasf_tensor(torch.cumsum(x_tr_t[:, :, 0], dim=1), gaf_size=self.config.gaf_size)
            gasf_va_t = compute_gasf_tensor(torch.cumsum(x_va_t[:, :, 0], dim=1), gaf_size=self.config.gaf_size)

        n_tr = len(x_tr_t)
        batch_size = min(self.config.batch_size, n_tr)
        best_state = {k: v.detach().clone() for k, v in self.model_.state_dict().items()}
        best_val = float("inf")
        patience_left = self.config.patience
        self.train_history_ = {"train_loss": [], "val_loss": []}

        for _ in range(self.config.epochs):
            self.model_.train()
            tr_losses: list[float] = []
            perm = torch.randperm(n_tr, device=self.device)
            for start in range(0, n_tr, batch_size):
                idx = perm[start : start + batch_size]
                xb = x_tr_t[idx]
                ub = u_tr_t[idx]
                ab = a_tr_t[idx]
                yb = y_tr_t[idx]
                gb = gasf_tr_t[idx]

                optimizer.zero_grad(set_to_none=True)
                preds, ae_recon, _ = self.model_(xb, ub, ab, gasf=gb)
                pred_loss = pinball_huber_loss(
                    preds, yb, self.config.quantiles, huber_weight=self.config.huber_weight
                )
                ae_loss = F.mse_loss(ae_recon, ub)
                loss = pred_loss + 0.1 * ae_loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model_.parameters(), self.config.grad_clip_norm)
                optimizer.step()
                tr_losses.append(float(loss.item()))

            scheduler.step()
            mean_tr = float(np.mean(tr_losses)) if tr_losses else 0.0

            self.model_.eval()
            with torch.no_grad():
                v_preds, v_recon, _ = self.model_(x_va_t, u_va_t, a_va_t, gasf=gasf_va_t)
                val_loss = float(
                    pinball_huber_loss(
                        v_preds, y_va_t, self.config.quantiles, huber_weight=self.config.huber_weight
                    ).item()
                    + 0.1 * F.mse_loss(v_recon, u_va_t).item()
                )

            self.train_history_["train_loss"].append(mean_tr)
            self.train_history_["val_loss"].append(val_loss)

            if val_loss < best_val - 1e-6:
                best_val = val_loss
                best_state = {k: v.detach().clone() for k, v in self.model_.state_dict().items()}
                patience_left = self.config.patience
            else:
                patience_left -= 1
                if patience_left <= 0:
                    break

        self.model_.load_state_dict(best_state)
        self.best_val_loss_ = float(best_val)
        self._is_fitted = True
        return self

    def predict(self, data: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        """Predice retornos acumulados cuantílicos (N, H, Q) y reconstruye precios futuros."""
        self._require_fitted()
        assert self.model_ is not None

        X_s = self.seq_scaler.transform(np.asarray(data["X_windows"], dtype=np.float32))
        U_s = self.univ_scaler.transform(np.asarray(data["X_universe"], dtype=np.float32))
        A_s = self.aux_scaler.transform(np.asarray(data["X_aux"], dtype=np.float32))
        base_close = np.asarray(data["base_close"], dtype=np.float64)

        self.model_.eval()
        with torch.no_grad():
            x_t = torch.tensor(X_s, dtype=torch.float32, device=self.device)
            u_t = torch.tensor(U_s, dtype=torch.float32, device=self.device)
            a_t = torch.tensor(A_s, dtype=torch.float32, device=self.device)
            preds_q, _, ae_mse = self.model_(x_t, u_t, a_t)
            ret_q = preds_q.cpu().numpy().astype(np.float64)
            mse_arr = ae_mse.squeeze(-1).cpu().numpy().astype(np.float64)

        # Garantizar no-cruce de cuantiles q_0.10 <= q_0.50 <= q_0.90 y acotar retornos extremos
        ret_q = np.sort(np.clip(ret_q, -0.5, 0.5), axis=-1)
        prices_q = base_close[:, None, None] * np.exp(ret_q)

        self.last_systemic_mse_ = float(mse_arr[-1])
        return {
            "predicted_returns_q": ret_q,  # (N, H, Q)
            "predicted_prices_q": prices_q,  # (N, H, Q)
            "systemic_risk_mse": mse_arr,  # (N,)
            "latest_systemic_risk_mse": float(mse_arr[-1]),
        }

    def get_state(self) -> dict[str, Any]:
        n_params = (
            sum(p.numel() for p in self.model_.parameters()) if self.model_ is not None else 0
        )
        return {
            "module": self.name,
            "fitted": self._is_fitted,
            "device": str(self.device),
            "n_parameters": n_params,
            "epochs_run": len(self.train_history_["train_loss"]),
            "best_val_loss": self.best_val_loss_,
            "last_systemic_risk_mse": self.last_systemic_mse_,
        }

    def export_checkpoint(self) -> dict[str, Any]:
        self._require_fitted()
        assert self.model_ is not None
        num_features = int(self.model_.temporal_proj[0].in_features)
        num_universe_assets = int(self.model_.autoencoder.encoder[0].in_features)
        aux_dim = int(
            self.model_.ctx_proj[0].in_features
            - self.config.ae_latent_dim
            - 1
            - self.config.gaf_latent_dim
        )
        return {
            "seq_scaler": self.seq_scaler.to_dict(),
            "univ_scaler": self.univ_scaler.to_dict(),
            "aux_scaler": self.aux_scaler.to_dict(),
            "model_dims": {
                "num_features": num_features,
                "num_universe_assets": num_universe_assets,
                "aux_dim": aux_dim,
                "horizon": int(self.model_.horizon),
            },
            "model_state": {k: v.detach().cpu() for k, v in self.model_.state_dict().items()},
            "train_history": {k: list(v) for k, v in self.train_history_.items()},
            "best_val_loss": self.best_val_loss_,
            "last_systemic_mse": self.last_systemic_mse_,
        }

    def load_checkpoint(self, state: dict[str, Any]) -> "MultimodalTransformerModule":
        self.seq_scaler.load_dict(state["seq_scaler"])
        self.univ_scaler.load_dict(state["univ_scaler"])
        self.aux_scaler.load_dict(state["aux_scaler"])
        dims = state["model_dims"]
        self.model_ = MultimodalTemporalTransformerNet(
            num_features=int(dims["num_features"]),
            num_universe_assets=int(dims["num_universe_assets"]),
            aux_dim=int(dims["aux_dim"]),
            horizon=int(dims["horizon"]),
            cfg=self.config,
        ).to(self.device)
        self.model_.load_state_dict(state["model_state"])
        self.model_.eval()
        self.train_history_ = {k: list(v) for k, v in state["train_history"].items()}
        self.best_val_loss_ = float(state["best_val_loss"])
        self.last_systemic_mse_ = float(state["last_systemic_mse"])
        self._is_fitted = True
        return self
