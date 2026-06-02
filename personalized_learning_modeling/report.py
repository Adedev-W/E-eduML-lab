"""Data containers for model training results."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.base import ClassifierMixin


@dataclass(slots=True)
class ModelResult:
    """Single model fit and evaluation output."""

    name: str
    strategy: str
    estimator: ClassifierMixin
    fit_seconds: float
    train_class_counts_before: dict[int, int]
    train_class_counts_after: dict[int, int]
    train_metrics: dict[str, float]
    test_metrics: dict[str, float]
    test_predictions: pd.Series
    test_scores: pd.Series
    confusion_matrix: np.ndarray
    classification_report: dict[str, Any]

    def summary(self) -> dict[str, float | str]:
        """Return a flattened summary row for tabular reporting."""

        summary: dict[str, float | str] = {
            "model": self.name,
            "strategy": self.strategy,
            "fit_seconds": float(self.fit_seconds),
            "train_no_dropout_before": self.train_class_counts_before.get(0, 0),
            "train_dropout_before": self.train_class_counts_before.get(1, 0),
            "train_no_dropout_after": self.train_class_counts_after.get(0, 0),
            "train_dropout_after": self.train_class_counts_after.get(1, 0),
        }
        for prefix, metrics in (("train", self.train_metrics), ("test", self.test_metrics)):
            for metric_name, metric_value in metrics.items():
                summary[f"{prefix}_{metric_name}"] = float(metric_value)
        return summary


@dataclass(slots=True)
class TrainingReport:
    """Aggregate report for the entire training run."""

    results: list[ModelResult]
    comparison_table: pd.DataFrame
    baseline_accuracy: float
    best_model_name: str
    figures: dict[str, Figure]
    target_mapping: dict[str, int]

    def get_result(self, name: str) -> ModelResult:
        """Return a model result by display name."""

        for result in self.results:
            if result.name == name:
                return result
        raise KeyError(f"Model result not found: {name}")

    @property
    def best_result(self) -> ModelResult:
        """Shortcut to the top-ranked result."""

        return self.get_result(self.best_model_name)


@dataclass(slots=True)
class StrategyComparisonReport:
    """Aggregate report for controlled imbalance-strategy comparisons."""

    results: list[ModelResult]
    comparison_table: pd.DataFrame
    logistic_table: pd.DataFrame
    class_distribution_table: pd.DataFrame
    baseline_accuracy: float
    positive_prevalence: float
    best_model_name: str
    best_strategy: str
    figures: dict[str, Figure]
    target_mapping: dict[str, int]

    def get_result(self, name: str, strategy: str) -> ModelResult:
        """Return one model result by model and strategy display names."""

        for result in self.results:
            if result.name == name and result.strategy == strategy:
                return result
        raise KeyError(f"Model result not found: {name} ({strategy})")

    @property
    def best_result(self) -> ModelResult:
        """Shortcut to the top-ranked benchmark result."""

        return self.get_result(self.best_model_name, self.best_strategy)
