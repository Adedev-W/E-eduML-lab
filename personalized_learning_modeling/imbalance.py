"""Imbalance strategies used for controlled model comparisons."""

from __future__ import annotations

from enum import Enum


class ImbalanceStrategy(str, Enum):
    """Mutually exclusive approaches for handling the dropout class imbalance."""

    ORIGINAL = "Original"
    CLASS_WEIGHT = "Class Weight"
    SMOTENC_0_5 = "SMOTENC 0.5"
    SMOTENC_1_0 = "SMOTENC 1.0"

    @property
    def uses_class_weights(self) -> bool:
        return self is ImbalanceStrategy.CLASS_WEIGHT

    @property
    def sampling_ratio(self) -> float | None:
        if self is ImbalanceStrategy.SMOTENC_0_5:
            return 0.5
        if self is ImbalanceStrategy.SMOTENC_1_0:
            return 1.0
        return None


DEFAULT_IMBALANCE_STRATEGIES = tuple(ImbalanceStrategy)
