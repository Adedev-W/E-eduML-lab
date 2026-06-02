"""High-level training orchestration for the personalized learning models."""

from __future__ import annotations

from time import perf_counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from personalized_learning_preprocessing import (
    PersonalizedLearningPreprocessor,
    PreprocessedSplit,
    RawDatasetSplit,
    TARGET_MAPPING,
)

from .config import ModelTrainingConfig
from .constants import CLASS_DISPLAY_NAMES, CLASS_LABELS, MODEL_NAMES
from .factory import ModelFactory
from .imbalance import DEFAULT_IMBALANCE_STRATEGIES, ImbalanceStrategy
from .pipeline import ImbalancePipelineFactory
from .report import ModelResult, StrategyComparisonReport, TrainingReport
from .visualizer import TrainingVisualizer


class ModelTrainer:
    """Train, evaluate, and visualize the four comparison models."""

    def __init__(
        self,
        config: ModelTrainingConfig | None = None,
        factory: ModelFactory | None = None,
        pipeline_factory: ImbalancePipelineFactory | None = None,
        visualizer: TrainingVisualizer | None = None,
    ) -> None:
        self.config = config or ModelTrainingConfig()
        self.factory = factory or ModelFactory(self.config)
        self.pipeline_factory = pipeline_factory or ImbalancePipelineFactory(
            random_state=self.config.random_state,
            scale_numeric=self.config.preprocessing.scale_numeric,
        )
        self.visualizer = visualizer or TrainingVisualizer()

    def train_dataset(
        self,
        data: str | Path | pd.DataFrame,
    ) -> TrainingReport:
        """Convenience entry point that handles preprocessing and training."""

        preprocessor = PersonalizedLearningPreprocessor(self.config.preprocessing)
        split = preprocessor.prepare_train_test(data)
        return self.train(split)

    def train_from_csv(self, csv_path: str | Path) -> TrainingReport:
        """Alias for ``train_dataset`` that emphasizes CSV input."""

        return self.train_dataset(csv_path)

    def train(self, split: PreprocessedSplit) -> TrainingReport:
        """Fit all models on the provided split and build a report."""

        model_map = self.factory.create_models(split.y_train)
        raw_results = [
            self._fit_and_evaluate(
                name,
                estimator,
                split,
                strategy=ImbalanceStrategy.CLASS_WEIGHT.value,
            )
            for name, estimator in model_map.items()
        ]
        baseline_accuracy = self._majority_baseline(split.y_test)
        comparison_table = self._build_comparison_table(raw_results, baseline_accuracy)
        ordered_results = self._order_results(raw_results, comparison_table["model"].tolist())
        figures = self.visualizer.build_figures(
            ordered_results,
            comparison_table,
            split.y_test,
            baseline_accuracy,
        )

        return TrainingReport(
            results=ordered_results,
            comparison_table=comparison_table,
            baseline_accuracy=baseline_accuracy,
            best_model_name=str(comparison_table.iloc[0]["model"]),
            figures=figures,
            target_mapping=TARGET_MAPPING.copy(),
        )

    def compare_strategies_dataset(
        self,
        data: str | Path | pd.DataFrame,
        strategies: tuple[ImbalanceStrategy, ...] = DEFAULT_IMBALANCE_STRATEGIES,
    ) -> StrategyComparisonReport:
        """Train the four models under controlled imbalance-handling strategies."""

        preprocessor = PersonalizedLearningPreprocessor(self.config.preprocessing)
        split = preprocessor.prepare_raw_train_test(data)
        return self.compare_strategies(split, strategies)

    def compare_strategies_from_csv(
        self,
        csv_path: str | Path,
        strategies: tuple[ImbalanceStrategy, ...] = DEFAULT_IMBALANCE_STRATEGIES,
    ) -> StrategyComparisonReport:
        """Alias for ``compare_strategies_dataset`` that emphasizes CSV input."""

        return self.compare_strategies_dataset(csv_path, strategies)

    def compare_strategies(
        self,
        split: RawDatasetSplit,
        strategies: tuple[ImbalanceStrategy, ...] = DEFAULT_IMBALANCE_STRATEGIES,
    ) -> StrategyComparisonReport:
        """Compare original, weighted, and SMOTENC pipelines on one raw split."""

        raw_results: list[ModelResult] = []
        for strategy in strategies:
            model_map = self.factory.create_models(
                split.y_train,
                use_class_weights=strategy.uses_class_weights,
            )
            for name, estimator in model_map.items():
                pipeline = self.pipeline_factory.create(estimator, strategy)
                raw_results.append(
                    self._fit_and_evaluate(
                        name,
                        pipeline,
                        split,
                        strategy=strategy.value,
                    )
                )

        baseline_accuracy = self._majority_baseline(split.y_test)
        positive_prevalence = self._positive_prevalence(split.y_test)
        comparison_table = self._build_comparison_table(raw_results, baseline_accuracy)
        ordered_results = self._order_strategy_results(raw_results, comparison_table)
        logistic_table = self._build_logistic_table(comparison_table, strategies)
        class_distribution_table = self._build_class_distribution_table(
            raw_results,
            strategies,
        )
        figures = self.visualizer.build_strategy_figures(
            ordered_results,
            comparison_table,
            logistic_table,
            class_distribution_table,
            split.y_test,
            baseline_accuracy,
            positive_prevalence,
        )
        best_row = comparison_table.iloc[0]

        return StrategyComparisonReport(
            results=ordered_results,
            comparison_table=comparison_table,
            logistic_table=logistic_table,
            class_distribution_table=class_distribution_table,
            baseline_accuracy=baseline_accuracy,
            positive_prevalence=positive_prevalence,
            best_model_name=str(best_row["model"]),
            best_strategy=str(best_row["strategy"]),
            figures=figures,
            target_mapping=TARGET_MAPPING.copy(),
        )

    def _fit_and_evaluate(
        self,
        name: str,
        estimator: object,
        split: PreprocessedSplit | RawDatasetSplit,
        *,
        strategy: str,
    ) -> ModelResult:
        start = perf_counter()
        fitted_estimator = estimator.fit(split.X_train, split.y_train)
        fit_seconds = perf_counter() - start
        train_class_counts_before = self._class_counts(split.y_train)
        train_class_counts_after = train_class_counts_before
        if hasattr(fitted_estimator, "named_steps"):
            train_class_counts_after = self.pipeline_factory.fitted_class_counts(
                fitted_estimator,
                split.y_train,
            )

        train_predictions = pd.Series(
            fitted_estimator.predict(split.X_train),
            index=split.X_train.index,
            name="prediction",
        )
        test_predictions = pd.Series(
            fitted_estimator.predict(split.X_test),
            index=split.X_test.index,
            name="prediction",
        )
        train_scores = self._prediction_scores(fitted_estimator, split.X_train)
        test_scores = self._prediction_scores(fitted_estimator, split.X_test)

        train_metrics = self._compute_metrics(split.y_train, train_predictions, train_scores)
        test_metrics = self._compute_metrics(split.y_test, test_predictions, test_scores)
        confusion = confusion_matrix(split.y_test, test_predictions, labels=CLASS_LABELS)
        report = classification_report(
            split.y_test,
            test_predictions,
            labels=CLASS_LABELS,
            target_names=CLASS_DISPLAY_NAMES,
            output_dict=True,
            zero_division=0,
        )

        return ModelResult(
            name=name,
            strategy=strategy,
            estimator=fitted_estimator,
            fit_seconds=fit_seconds,
            train_class_counts_before=train_class_counts_before,
            train_class_counts_after=train_class_counts_after,
            train_metrics=train_metrics,
            test_metrics=test_metrics,
            test_predictions=test_predictions,
            test_scores=test_scores,
            confusion_matrix=confusion,
            classification_report=report,
        )

    def _prediction_scores(self, estimator: object, features: pd.DataFrame) -> pd.Series:
        """Return a continuous score suitable for ROC/AUC calculations."""

        try:
            predicted_probabilities = estimator.predict_proba(features)
        except Exception:  # pragma: no cover - fallback path for estimators without proba
            predicted_probabilities = None

        if predicted_probabilities is not None:
            scores = np.asarray(predicted_probabilities)
            if scores.ndim == 2:
                scores = scores[:, 1]
            return pd.Series(scores, index=features.index, name="score")

        if hasattr(estimator, "decision_function"):
            scores = np.asarray(estimator.decision_function(features))
            return pd.Series(scores, index=features.index, name="score")

        raise RuntimeError(
            f"Estimator {type(estimator).__name__} does not expose predict_proba or decision_function."
        )

    def _compute_metrics(
        self,
        y_true: pd.Series,
        y_pred: pd.Series,
        y_score: pd.Series | None,
    ) -> dict[str, float]:
        metrics = {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
            "precision": float(precision_score(y_true, y_pred, zero_division=0)),
            "recall": float(recall_score(y_true, y_pred, zero_division=0)),
            "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        }

        if y_score is not None and len(np.unique(y_true)) > 1:
            metrics["roc_auc"] = float(roc_auc_score(y_true, y_score))
            metrics["pr_auc"] = float(average_precision_score(y_true, y_score))
        else:
            metrics["roc_auc"] = float("nan")
            metrics["pr_auc"] = float("nan")

        return metrics

    def _majority_baseline(self, y_true: pd.Series) -> float:
        """Baseline accuracy obtained by predicting the majority class."""

        class_counts = y_true.value_counts(normalize=True)
        return float(class_counts.max())

    def _positive_prevalence(self, y_true: pd.Series) -> float:
        """Baseline PR-AUC obtained by using the positive-class prevalence."""

        return float((y_true == 1).mean())

    def _build_comparison_table(
        self,
        results: list[ModelResult],
        baseline_accuracy: float,
    ) -> pd.DataFrame:
        """Create the tabular summary used in the notebook and charts."""

        comparison_table = pd.DataFrame([result.summary() for result in results])
        comparison_table["test_accuracy_vs_baseline"] = (
            comparison_table["test_accuracy"] - baseline_accuracy
        )
        comparison_table = comparison_table.sort_values(
            by=["test_pr_auc", "test_roc_auc", "test_balanced_accuracy", "fit_seconds"],
            ascending=[False, False, False, True],
            na_position="last",
        ).reset_index(drop=True)
        comparison_table.insert(0, "rank", np.arange(1, len(comparison_table) + 1))
        return comparison_table

    def _order_results(
        self,
        results: list[ModelResult],
        ordered_names: list[str],
    ) -> list[ModelResult]:
        lookup = {result.name: result for result in results}
        return [lookup[name] for name in ordered_names]

    def _order_strategy_results(
        self,
        results: list[ModelResult],
        comparison_table: pd.DataFrame,
    ) -> list[ModelResult]:
        lookup = {(result.name, result.strategy): result for result in results}
        return [
            lookup[(str(row["model"]), str(row["strategy"]))]
            for _, row in comparison_table.iterrows()
        ]

    def _build_logistic_table(
        self,
        comparison_table: pd.DataFrame,
        strategies: tuple[ImbalanceStrategy, ...],
    ) -> pd.DataFrame:
        strategy_order = {strategy.value: index for index, strategy in enumerate(strategies)}
        table = comparison_table[
            comparison_table["model"] == MODEL_NAMES[0]
        ].copy()
        table["_strategy_order"] = table["strategy"].map(strategy_order)
        return table.sort_values("_strategy_order").drop(columns="_strategy_order").reset_index(
            drop=True
        )

    def _build_class_distribution_table(
        self,
        results: list[ModelResult],
        strategies: tuple[ImbalanceStrategy, ...],
    ) -> pd.DataFrame:
        lookup = {
            result.strategy: result
            for result in results
            if result.name == MODEL_NAMES[0]
        }
        rows = []
        for strategy in strategies:
            result = lookup[strategy.value]
            rows.append(
                {
                    "strategy": strategy.value,
                    "train_no_dropout_before": result.train_class_counts_before.get(0, 0),
                    "train_dropout_before": result.train_class_counts_before.get(1, 0),
                    "train_no_dropout_after": result.train_class_counts_after.get(0, 0),
                    "train_dropout_after": result.train_class_counts_after.get(1, 0),
                }
            )
        return pd.DataFrame(rows)

    def _class_counts(self, target: pd.Series) -> dict[int, int]:
        return {int(label): int(count) for label, count in target.value_counts().items()}
