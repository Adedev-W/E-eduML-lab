import unittest
from pathlib import Path

import matplotlib
from matplotlib.figure import Figure
from sklearn.model_selection import train_test_split

from personalized_learning_modeling import (
    CLASS_LABELS,
    ImbalancePipelineFactory,
    ImbalanceStrategy,
    MODEL_NAMES,
    ModelFactory,
    ModelTrainer,
    ModelTrainingConfig,
)
from personalized_learning_preprocessing import (
    NOMINAL_FEATURES,
    ORDINAL_FEATURES,
    PersonalizedLearningPreprocessor,
    TARGET_COLUMN,
)


matplotlib.use("Agg")


DATASET_PATH = Path(__file__).resolve().parents[1] / "personalized_learning_dataset.csv"


class ModelTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.preprocessor = PersonalizedLearningPreprocessor()
        cls.raw_df = cls.preprocessor.load_dataset(DATASET_PATH)
        cls.subset, _ = train_test_split(
            cls.raw_df,
            train_size=2000,
            stratify=cls.raw_df[TARGET_COLUMN],
            random_state=42,
        )

    def test_train_dataset_returns_full_report(self) -> None:
        trainer = ModelTrainer(ModelTrainingConfig())
        report = trainer.train_dataset(self.subset)

        self.assertEqual(len(report.results), 4)
        self.assertEqual(set(report.comparison_table["model"]), set(MODEL_NAMES))
        self.assertEqual(report.comparison_table.iloc[0]["model"], report.best_model_name)
        self.assertEqual(report.best_result.name, report.best_model_name)
        self.assertTrue(report.comparison_table["test_accuracy"].between(0, 1).all())
        self.assertTrue(report.comparison_table["test_f1"].between(0, 1).all())
        self.assertTrue(report.comparison_table["test_roc_auc"].between(0, 1).all())
        self.assertGreaterEqual(report.baseline_accuracy, 0.0)
        self.assertLessEqual(report.baseline_accuracy, 1.0)
        self.assertEqual(report.target_mapping, {"No": 0, "Yes": 1})

        self.assertEqual(set(report.figures), {
            "metric_comparison",
            "accuracy_comparison",
            "confusion_matrices",
            "roc_curve",
            "precision_recall_curve",
        })
        for figure in report.figures.values():
            self.assertIsInstance(figure, Figure)

        best_row = report.comparison_table.iloc[0]
        self.assertGreaterEqual(best_row["test_f1"], report.comparison_table.iloc[-1]["test_f1"])
        self.assertTrue(all(result.confusion_matrix.shape == (2, 2) for result in report.results))
        self.assertTrue(all(result.test_predictions.isin(CLASS_LABELS).all() for result in report.results))

    def test_smotenc_resampling_ratios_and_categories_are_valid(self) -> None:
        split = self.preprocessor.prepare_raw_train_test(self.subset)
        pipeline_factory = ImbalancePipelineFactory()
        transformed = pipeline_factory.build_pre_sampler().fit_transform(split.X_train)
        categorical_features = [*NOMINAL_FEATURES, *ORDINAL_FEATURES]

        for strategy, expected_ratio in (
            (ImbalanceStrategy.SMOTENC_0_5, 0.5),
            (ImbalanceStrategy.SMOTENC_1_0, 1.0),
        ):
            sampler = pipeline_factory.build_sampler(strategy)
            sampled_features, sampled_target = sampler.fit_resample(transformed, split.y_train)
            counts = sampled_target.value_counts()

            self.assertAlmostEqual(counts[1] / counts[0], expected_ratio, places=2)
            for column in categorical_features:
                self.assertTrue(
                    set(sampled_features[column]).issubset(set(transformed[column]))
                )

    def test_class_weight_and_smotenc_are_mutually_exclusive(self) -> None:
        split = self.preprocessor.prepare_raw_train_test(self.subset)
        factory = ModelFactory()

        weighted = factory.create_models(split.y_train, use_class_weights=True)
        unweighted = factory.create_models(split.y_train, use_class_weights=False)

        self.assertEqual(weighted["Logistic Regression"].class_weight, "balanced")
        self.assertIsNone(unweighted["Logistic Regression"].class_weight)
        self.assertGreater(weighted["XGBoost"].scale_pos_weight, 1.0)
        self.assertEqual(unweighted["XGBoost"].scale_pos_weight, 1.0)

    def test_compare_strategies_returns_logistic_proof_and_full_benchmark(self) -> None:
        config = ModelTrainingConfig(
            random_forest_estimators=20,
            xgb_n_estimators=20,
        )
        report = ModelTrainer(config).compare_strategies_dataset(self.subset)

        self.assertEqual(len(report.results), 16)
        self.assertEqual(len(report.logistic_table), 4)
        self.assertEqual(len(report.class_distribution_table), 4)
        self.assertEqual(set(report.comparison_table["model"]), set(MODEL_NAMES))
        self.assertEqual(
            set(report.comparison_table["strategy"]),
            {strategy.value for strategy in ImbalanceStrategy},
        )
        self.assertTrue(report.comparison_table["test_pr_auc"].between(0, 1).all())
        self.assertTrue(report.comparison_table["test_balanced_accuracy"].between(0, 1).all())
        self.assertEqual(report.best_result.name, report.best_model_name)
        self.assertEqual(report.best_result.strategy, report.best_strategy)
        self.assertEqual(set(report.figures), {
            "train_class_distribution",
            "logistic_metric_comparison",
            "logistic_confusion_matrices",
            "logistic_roc_curve",
            "logistic_precision_recall_curve",
            "benchmark_metric_heatmap",
            "benchmark_pr_auc",
        })

        expected_test_index = set(
            self.preprocessor.prepare_raw_train_test(self.subset).X_test.index
        )
        self.assertTrue(
            all(set(result.test_predictions.index) == expected_test_index for result in report.results)
        )


if __name__ == "__main__":
    unittest.main()
