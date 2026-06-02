"""Leakage-safe model pipelines for mixed-type SMOTENC experiments."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from personalized_learning_preprocessing import (
    NOMINAL_FEATURES,
    NUMERIC_FEATURES,
    ORDINAL_CATEGORIES,
    ORDINAL_FEATURES,
)

from .imbalance import ImbalanceStrategy

try:  # pragma: no cover - import availability depends on environment
    from imblearn.over_sampling import SMOTENC
    from imblearn.pipeline import Pipeline as ImbalancedPipeline
except ImportError:  # pragma: no cover - surfaced as a clear runtime error
    SMOTENC = None  # type: ignore[assignment]
    ImbalancedPipeline = None  # type: ignore[assignment]


CATEGORICAL_FEATURES = [*NOMINAL_FEATURES, *ORDINAL_FEATURES]


class ImbalancePipelineFactory:
    """Build pipelines that apply SMOTENC only while fitting training data."""

    def __init__(self, *, random_state: int = 42, scale_numeric: bool = True) -> None:
        self.random_state = random_state
        self.scale_numeric = scale_numeric

    def create(
        self,
        estimator: ClassifierMixin,
        strategy: ImbalanceStrategy,
    ) -> ClassifierMixin:
        """Create one preprocessing, sampling, encoding, and estimator pipeline."""

        self._ensure_dependency()
        assert ImbalancedPipeline is not None
        return ImbalancedPipeline(
            steps=[
                ("pre_sampler", self.build_pre_sampler()),
                ("sampler", self.build_sampler(strategy)),
                ("encoder", self.build_encoder()),
                ("model", estimator),
            ]
        )

    def build_pre_sampler(self) -> ColumnTransformer:
        """Impute all features and scale numeric values before distance sampling."""

        numeric_steps: list[tuple[str, object]] = [
            ("imputer", SimpleImputer(strategy="median")),
        ]
        if self.scale_numeric:
            numeric_steps.append(("scaler", StandardScaler()))

        transformer = ColumnTransformer(
            transformers=[
                ("numeric", Pipeline(numeric_steps), NUMERIC_FEATURES),
                (
                    "categorical",
                    SimpleImputer(strategy="most_frequent"),
                    CATEGORICAL_FEATURES,
                ),
            ],
            remainder="drop",
            verbose_feature_names_out=False,
        )
        transformer.set_output(transform="pandas")
        return transformer

    def build_sampler(self, strategy: ImbalanceStrategy) -> object:
        """Create the sampler or a passthrough marker for non-SMOTENC strategies."""

        if strategy.sampling_ratio is None:
            return "passthrough"

        self._ensure_dependency()
        assert SMOTENC is not None
        return SMOTENC(
            categorical_features=CATEGORICAL_FEATURES,
            sampling_strategy=strategy.sampling_ratio,
            random_state=self.random_state,
        )

    def build_encoder(self) -> ColumnTransformer:
        """Encode categories only after synthetic training records are generated."""

        transformer = ColumnTransformer(
            transformers=[
                ("numeric", "passthrough", NUMERIC_FEATURES),
                (
                    "nominal",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                    NOMINAL_FEATURES,
                ),
                (
                    "ordinal",
                    OrdinalEncoder(
                        categories=[
                            ORDINAL_CATEGORIES[column] for column in ORDINAL_FEATURES
                        ],
                        handle_unknown="use_encoded_value",
                        unknown_value=-1,
                        dtype=np.int64,
                    ),
                    ORDINAL_FEATURES,
                ),
            ],
            remainder="drop",
            verbose_feature_names_out=True,
        )
        transformer.set_output(transform="pandas")
        return transformer

    @staticmethod
    def fitted_class_counts(
        estimator: ClassifierMixin,
        y_train: pd.Series,
    ) -> dict[int, int]:
        """Return class counts after the fitted pipeline's optional sampler."""

        counts = {int(label): int(count) for label, count in y_train.value_counts().items()}
        sampler = estimator.named_steps["sampler"]  # type: ignore[attr-defined]
        if sampler == "passthrough":
            return counts

        for label, generated_count in sampler.sampling_strategy_.items():
            label_value = int(label)
            counts[label_value] = counts.get(label_value, 0) + int(generated_count)
        return counts

    @staticmethod
    def _ensure_dependency() -> None:
        if SMOTENC is None or ImbalancedPipeline is None:
            raise ImportError(
                "imbalanced-learn is required for strategy comparison. "
                "Install project dependencies with `pip install -r requirements.txt`."
            )
