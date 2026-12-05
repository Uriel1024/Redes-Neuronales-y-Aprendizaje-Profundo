"""Escaladores temporales sin fuga de información (no lookahead bias)."""

from __future__ import annotations

import numpy as np


class TemporalStandardScaler:
    """Estandarización z-score ajustada únicamente sobre la partición de entrenamiento."""

    def __init__(self, eps: float = 1e-8) -> None:
        self.eps = eps
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "TemporalStandardScaler":
        arr = np.asarray(X, dtype=np.float32)
        if arr.ndim == 3:
            flat = arr.reshape(-1, arr.shape[-1])
        else:
            flat = arr
        self.mean_ = np.nanmean(flat, axis=0)
        self.std_ = np.nanstd(flat, axis=0)
        self.std_ = np.where(self.std_ < self.eps, 1.0, self.std_)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("TemporalStandardScaler debe ajustarse con .fit() antes de .transform().")
        arr = np.asarray(X, dtype=np.float32)
        scaled = (arr - self.mean_) / self.std_
        return np.nan_to_num(scaled, nan=0.0, posinf=5.0, neginf=-5.0)

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)

    def to_dict(self) -> dict[str, np.ndarray | None]:
        return {"mean": self.mean_, "std": self.std_}

    def load_dict(self, state: dict[str, np.ndarray | None]) -> "TemporalStandardScaler":
        self.mean_ = state["mean"]
        self.std_ = state["std"]
        return self
