"""Caché y gestión de checkpoints preentrenados para AlphaPulse Engine."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from alphapulse.config import AlphaPulseConfig
from alphapulse.core.base import MarketBundle
from alphapulse.pipeline import AlphaPulseEngine

DEFAULT_CHECKPOINT_DIR = Path("checkpoints")


def build_cache_signature(config: AlphaPulseConfig, source: str) -> dict[str, Any]:
    """Construye la firma determinista que identifica la compatibilidad de un checkpoint."""
    return {
        "target_ticker": config.data.target_ticker.upper(),
        "universe_tickers": [t.upper() for t in config.data.universe_tickers],
        "macro_tickers": [t.upper() for t in config.data.macro_tickers],
        "period": config.data.period,
        "interval": config.data.interval,
        "lookback_window": int(config.data.lookback_window),
        "forecast_horizon": int(config.data.forecast_horizon),
        "source": source,
        "transformer": {
            "d_model": int(config.transformer.d_model),
            "nhead": int(config.transformer.nhead),
            "num_encoder_layers": int(config.transformer.num_encoder_layers),
            "dim_feedforward": int(config.transformer.dim_feedforward),
            "ae_latent_dim": int(config.transformer.ae_latent_dim),
            "gaf_size": int(config.transformer.gaf_size),
            "gaf_latent_dim": int(config.transformer.gaf_latent_dim),
            "quantiles": list(config.transformer.quantiles),
            "epochs": int(config.transformer.epochs),
        },
    }


def get_checkpoint_path(
    config: AlphaPulseConfig,
    source: str,
    cache_dir: str | Path = DEFAULT_CHECKPOINT_DIR,
) -> Path:
    """Devuelve la ruta de checkpoint correspondiente a la firma de configuración."""
    sig = build_cache_signature(config, source)
    encoded = json.dumps(sig, sort_keys=True).encode("utf-8")
    digest = hashlib.sha256(encoded).hexdigest()[:12]
    safe_ticker = config.data.target_ticker.upper().replace("^", "")
    return Path(cache_dir) / f"{safe_ticker}_{source}_{digest}.pt"


def is_checkpoint_fresh(
    metadata: dict[str, Any],
    expected_signature: dict[str, Any],
    max_age_hours: float | None = 24.0,
) -> bool:
    """Valida que el checkpoint coincida en firma y no exceda su antigüedad máxima."""
    if metadata.get("signature") != expected_signature:
        return False
    if max_age_hours is None:
        return True
    trained_at_raw = metadata.get("trained_at")
    if not trained_at_raw:
        return False
    try:
        trained_at = datetime.fromisoformat(str(trained_at_raw))
        if trained_at.tzinfo is None:
            trained_at = trained_at.replace(tzinfo=timezone.utc)
        age_hours = (datetime.now(timezone.utc) - trained_at).total_seconds() / 3600.0
        return age_hours <= max_age_hours
    except ValueError:
        return False


def load_or_fit_engine(
    config: AlphaPulseConfig,
    bundle: MarketBundle,
    cache_dir: str | Path = DEFAULT_CHECKPOINT_DIR,
    max_age_hours: float | None = 24.0,
    force_retrain: bool = False,
    use_cache: bool = True,
) -> tuple[AlphaPulseEngine, bool]:
    """Carga un motor preentrenado válido o entrena desde cero y guarda el checkpoint.

    Retorna (engine, loaded_from_cache).
    """
    ckpt_path = get_checkpoint_path(config, bundle.source, cache_dir=cache_dir)
    expected_sig = build_cache_signature(config, bundle.source)

    if use_cache and not force_retrain and ckpt_path.exists():
        try:
            engine, metadata = AlphaPulseEngine.load_checkpoint(ckpt_path, device=config.device)
            if is_checkpoint_fresh(metadata, expected_sig, max_age_hours=max_age_hours):
                return engine, True
        except Exception:
            pass

    engine = AlphaPulseEngine(config)
    engine.fit(bundle)

    if use_cache:
        meta = {
            "signature": expected_sig,
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "latest_data_date": (
                str(engine._dataset.latest_date.date()) if engine._dataset is not None else None
            ),
        }
        engine.save_checkpoint(ckpt_path, metadata=meta)

    return engine, False
