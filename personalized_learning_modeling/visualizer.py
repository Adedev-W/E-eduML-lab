"""Plotting helpers for model comparison charts."""

from __future__ import annotations

from math import ceil

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.figure import Figure
from sklearn.metrics import ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay

from .constants import CLASS_DISPLAY_NAMES, METRIC_KEYS, MODEL_NAMES
from .imbalance import ImbalanceStrategy
from .report import ModelResult


class TrainingVisualizer:
    """Create all charts used in the training report."""

    def build_figures(
        self,
        results: list[ModelResult],
        comparison_table: pd.DataFrame,
        y_test: pd.Series,
        baseline_accuracy: float,
    ) -> dict[str, Figure]:
        """Build the full visualization bundle for a training report."""

        figures = {
            "metric_comparison": self.plot_metric_comparison(comparison_table),
            "accuracy_comparison": self.plot_accuracy_comparison(
                comparison_table,
                baseline_accuracy=baseline_accuracy,
            ),
            "confusion_matrices": self.plot_confusion_matrices(results),
            "roc_curve": self.plot_roc_curves(results, y_test),
            "precision_recall_curve": self.plot_precision_recall_curves(results, y_test),
        }
        self._close_figures(figures)
        return figures

    def build_strategy_figures(
        self,
        results: list[ModelResult],
        comparison_table: pd.DataFrame,
        logistic_table: pd.DataFrame,
        class_distribution_table: pd.DataFrame,
        y_test: pd.Series,
        baseline_accuracy: float,
        positive_prevalence: float,
    ) -> dict[str, Figure]:
        """Build charts for the Logistic Regression proof and full benchmark."""

        logistic_results = [
            result for result in results if result.name == MODEL_NAMES[0]
        ]
        logistic_lookup = {result.strategy: result for result in logistic_results}
        ordered_logistic_results = [
            logistic_lookup[strategy] for strategy in logistic_table["strategy"]
        ]
        figures = {
            "train_class_distribution": self.plot_train_class_distribution(
                class_distribution_table
            ),
            "logistic_metric_comparison": self.plot_metric_comparison(
                logistic_table,
                label_column="strategy",
                title="Logistic Regression Metrics by Imbalance Strategy",
            ),
            "logistic_confusion_matrices": self.plot_confusion_matrices(
                ordered_logistic_results,
                use_strategy_titles=True,
                title="Logistic Regression Confusion Matrices",
            ),
            "logistic_roc_curve": self.plot_roc_curves(
                ordered_logistic_results,
                y_test,
                use_strategy_labels=True,
                title="Logistic Regression ROC Curves",
            ),
            "logistic_precision_recall_curve": self.plot_precision_recall_curves(
                ordered_logistic_results,
                y_test,
                use_strategy_labels=True,
                positive_prevalence=positive_prevalence,
                title="Logistic Regression Precision-Recall Curves",
            ),
            "benchmark_metric_heatmap": self.plot_benchmark_metric_heatmap(
                comparison_table
            ),
            "benchmark_pr_auc": self.plot_benchmark_pr_auc(
                comparison_table,
                positive_prevalence=positive_prevalence,
            ),
        }
        self._close_figures(figures)
        return figures

    def plot_metric_comparison(
        self,
        comparison_table: pd.DataFrame,
        *,
        label_column: str = "model",
        title: str = "Test Metric Comparison",
    ) -> Figure:
        """Show test-set metric comparison across all models."""

        fig, ax = plt.subplots(figsize=(13, 6))
        metric_columns = [f"test_{metric}" for metric in METRIC_KEYS]
        metric_labels = {
            "test_accuracy": "Accuracy",
            "test_balanced_accuracy": "Balanced Accuracy",
            "test_precision": "Precision",
            "test_recall": "Recall",
            "test_f1": "F1",
            "test_roc_auc": "ROC-AUC",
            "test_pr_auc": "PR-AUC",
        }
        x = np.arange(len(comparison_table), dtype=float)
        width = 0.11
        offsets = np.linspace(
            -(len(metric_columns) - 1) / 2,
            (len(metric_columns) - 1) / 2,
            num=len(metric_columns),
        )

        colors = [
            "#1d3557",
            "#457b9d",
            "#2a9d8f",
            "#e76f51",
            "#f4a261",
            "#8d6e63",
            "#6a994e",
        ]
        for offset, metric_column, color in zip(offsets, metric_columns, colors, strict=True):
            ax.bar(
                x + offset * width,
                comparison_table[metric_column].astype(float),
                width=width,
                label=metric_labels[metric_column],
                color=color,
            )

        ax.set_title(title)
        ax.set_xlabel(label_column.replace("_", " ").title())
        ax.set_ylabel("Score")
        ax.set_xticks(x)
        ax.set_xticklabels(comparison_table[label_column], rotation=15, ha="right")
        ax.set_ylim(0.0, 1.05)
        ax.grid(axis="y", linestyle="--", alpha=0.3)
        ax.legend(ncols=3, frameon=False)
        fig.tight_layout()
        return fig

    def plot_accuracy_comparison(
        self,
        comparison_table: pd.DataFrame,
        *,
        baseline_accuracy: float,
    ) -> Figure:
        """Show train vs test accuracy with a naive baseline reference."""

        fig, ax = plt.subplots(figsize=(11, 6))
        x = np.arange(len(comparison_table), dtype=float)
        width = 0.32

        ax.bar(
            x - width / 2,
            comparison_table["train_accuracy"].astype(float),
            width=width,
            label="Train Accuracy",
            color="#264653",
        )
        ax.bar(
            x + width / 2,
            comparison_table["test_accuracy"].astype(float),
            width=width,
            label="Test Accuracy",
            color="#e9c46a",
        )
        ax.axhline(
            baseline_accuracy,
            linestyle="--",
            color="#e76f51",
            linewidth=2,
            label=f"Majority Baseline ({baseline_accuracy:.3f})",
        )

        ax.set_title("Training vs Test Accuracy")
        ax.set_xlabel("Model")
        ax.set_ylabel("Accuracy")
        ax.set_xticks(x)
        ax.set_xticklabels(comparison_table["model"], rotation=15, ha="right")
        ax.set_ylim(0.0, 1.05)
        ax.grid(axis="y", linestyle="--", alpha=0.3)
        ax.legend(frameon=False)
        fig.tight_layout()
        return fig

    def plot_confusion_matrices(
        self,
        results: list[ModelResult],
        *,
        use_strategy_titles: bool = False,
        title: str = "Confusion Matrices",
    ) -> Figure:
        """Show one confusion matrix per model in a compact grid."""

        n_models = len(results)
        n_cols = 2
        n_rows = ceil(n_models / n_cols)
        fig, axes = plt.subplots(
            n_rows,
            n_cols,
            figsize=(12, max(1, n_rows) * 5),
        )
        axes_array = np.atleast_1d(axes).reshape(n_rows, n_cols)

        for ax, result in zip(axes_array.flat, results, strict=False):
            display = ConfusionMatrixDisplay(
                confusion_matrix=result.confusion_matrix,
                display_labels=CLASS_DISPLAY_NAMES,
            )
            display.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
            ax.set_title(result.strategy if use_strategy_titles else result.name)

        for ax in list(axes_array.flat)[n_models:]:
            ax.axis("off")

        fig.suptitle(title, y=1.02)
        fig.tight_layout()
        return fig

    def plot_roc_curves(
        self,
        results: list[ModelResult],
        y_test: pd.Series,
        *,
        use_strategy_labels: bool = False,
        title: str = "ROC Curves",
    ) -> Figure:
        """Overlay ROC curves for all models."""

        fig, ax = plt.subplots(figsize=(9, 7))

        for result in results:
            RocCurveDisplay.from_predictions(
                y_test,
                result.test_scores,
                name=result.strategy if use_strategy_labels else result.name,
                ax=ax,
                plot_chance_level=False,
            )

        ax.plot(
            [0, 1],
            [0, 1],
            linestyle="--",
            color="#6c757d",
            linewidth=1.5,
            label="Chance",
        )
        ax.set_title(title)
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.legend(loc="lower right", frameon=False)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        return fig

    def plot_precision_recall_curves(
        self,
        results: list[ModelResult],
        y_test: pd.Series,
        *,
        use_strategy_labels: bool = False,
        positive_prevalence: float | None = None,
        title: str = "Precision-Recall Curves",
    ) -> Figure:
        """Overlay precision-recall curves with the positive prevalence baseline."""

        fig, ax = plt.subplots(figsize=(9, 7))
        for result in results:
            PrecisionRecallDisplay.from_predictions(
                y_test,
                result.test_scores,
                name=result.strategy if use_strategy_labels else result.name,
                ax=ax,
            )

        baseline = float((y_test == 1).mean()) if positive_prevalence is None else positive_prevalence
        ax.axhline(
            baseline,
            linestyle="--",
            color="#6c757d",
            linewidth=1.5,
            label=f"Positive Prevalence ({baseline:.3f})",
        )
        ax.set_title(title)
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.legend(loc="best", frameon=False)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        return fig

    def plot_train_class_distribution(
        self,
        class_distribution_table: pd.DataFrame,
    ) -> Figure:
        """Show training-class counts after each mutually exclusive strategy."""

        fig, ax = plt.subplots(figsize=(10, 6))
        x = np.arange(len(class_distribution_table), dtype=float)
        width = 0.34
        ax.bar(
            x - width / 2,
            class_distribution_table["train_no_dropout_after"],
            width=width,
            color="#264653",
            label="No Dropout",
        )
        ax.bar(
            x + width / 2,
            class_distribution_table["train_dropout_after"],
            width=width,
            color="#e76f51",
            label="Dropout",
        )
        ax.set_title("Training Class Distribution After Strategy")
        ax.set_xlabel("Strategy")
        ax.set_ylabel("Training Records")
        ax.set_xticks(x)
        ax.set_xticklabels(class_distribution_table["strategy"], rotation=15, ha="right")
        ax.grid(axis="y", linestyle="--", alpha=0.3)
        ax.legend(frameon=False)
        fig.tight_layout()
        return fig

    def plot_benchmark_metric_heatmap(self, comparison_table: pd.DataFrame) -> Figure:
        """Show robust benchmark metrics for every model-strategy pair."""

        metric_columns = [
            "test_balanced_accuracy",
            "test_f1",
            "test_roc_auc",
            "test_pr_auc",
        ]
        labels = ["Balanced Acc.", "F1", "ROC-AUC", "PR-AUC"]
        table = comparison_table.copy()
        row_labels = table["model"] + "\n" + table["strategy"]
        values = table[metric_columns].to_numpy(dtype=float)
        fig, ax = plt.subplots(figsize=(10, max(7, len(table) * 0.48)))
        image = ax.imshow(values, cmap="YlGnBu", vmin=0.0, vmax=1.0, aspect="auto")
        for row_index in range(values.shape[0]):
            for column_index in range(values.shape[1]):
                ax.text(
                    column_index,
                    row_index,
                    f"{values[row_index, column_index]:.3f}",
                    ha="center",
                    va="center",
                    color="black",
                    fontsize=8,
                )
        ax.set_title("Benchmark Metrics: 4 Models x 4 Strategies")
        ax.set_xticks(np.arange(len(labels)))
        ax.set_xticklabels(labels)
        ax.set_yticks(np.arange(len(row_labels)))
        ax.set_yticklabels(row_labels, fontsize=8)
        fig.colorbar(image, ax=ax, label="Score")
        fig.tight_layout()
        return fig

    def plot_benchmark_pr_auc(
        self,
        comparison_table: pd.DataFrame,
        *,
        positive_prevalence: float,
    ) -> Figure:
        """Compare PR-AUC by model and strategy against the naive baseline."""

        pivot = comparison_table.pivot(
            index="model",
            columns="strategy",
            values="test_pr_auc",
        ).reindex(
            index=MODEL_NAMES,
            columns=[strategy.value for strategy in ImbalanceStrategy],
        )
        fig, ax = plt.subplots(figsize=(12, 6))
        pivot.plot(kind="bar", ax=ax, width=0.8)
        ax.axhline(
            positive_prevalence,
            linestyle="--",
            color="#6c757d",
            linewidth=1.5,
            label=f"Positive Prevalence ({positive_prevalence:.3f})",
        )
        ax.set_title("Benchmark PR-AUC by Imbalance Strategy")
        ax.set_xlabel("Model")
        ax.set_ylabel("PR-AUC")
        ax.set_ylim(0.0, 1.05)
        ax.tick_params(axis="x", rotation=15)
        ax.grid(axis="y", linestyle="--", alpha=0.3)
        ax.legend(frameon=False, ncols=3)
        fig.tight_layout()
        return fig

    @staticmethod
    def _close_figures(figures: dict[str, Figure]) -> None:
        """Prevent notebook backends from displaying report figures prematurely."""

        for figure in figures.values():
            plt.close(figure)
