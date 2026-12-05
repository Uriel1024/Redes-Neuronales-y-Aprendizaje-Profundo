"""Módulos neuronales 1 al 5 de AlphaPulse Engine."""

from alphapulse.modules.baseline import BaselineTrendModule
from alphapulse.modules.patterns_vol import (
    HopfieldAssociativeMemory,
    PatternsVolatilityModule,
    RBFVolatilitySurface,
    RecurrentMLPBaseline,
)
from alphapulse.modules.safeguard import SafeguardModule
from alphapulse.modules.transformer_core import (
    MultimodalTemporalTransformerNet,
    MultimodalTransformerModule,
    TreeStructuredSentimentEncoder,
)
from alphapulse.modules.unsupervised import FuzzyART, KohonenSOM2D, UnsupervisedRegimeModule

__all__ = [
    "BaselineTrendModule",
    "FuzzyART",
    "HopfieldAssociativeMemory",
    "KohonenSOM2D",
    "MultimodalTemporalTransformerNet",
    "MultimodalTransformerModule",
    "PatternsVolatilityModule",
    "RBFVolatilitySurface",
    "RecurrentMLPBaseline",
    "SafeguardModule",
    "TreeStructuredSentimentEncoder",
    "UnsupervisedRegimeModule",
]
