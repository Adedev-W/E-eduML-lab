import unittest
from pathlib import Path

import pandas as pd

from personalized_learning_preprocessing import (
    FEATURE_COLUMNS,
    ORDINAL_FEATURES,
    PersonalizedLearningPreprocessor,
    TARGET_COLUMN,
)


DATASET_PATH = Path(__file__).resolve().parents[1] / "personalized_learning_dataset.csv"


class PersonalizedLearningPreprocessorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.preprocessor = PersonalizedLearningPreprocessor()
        cls.raw_df = cls.preprocessor.load_dataset(DATASET_PATH)

    def test_validate_raw_schema_passes(self) -> None:
        self.preprocessor.validate_schema(self.raw_df, require_target=True)

    def test_prepare_train_test_returns_expected_split(self) -> None:
        split = self.preprocessor.prepare_train_test(self.raw_df)

        self.assertEqual(len(split.X_train), 8000)
        self.assertEqual(len(split.X_test), 2000)
        self.assertEqual(len(split.y_train) + len(split.y_test), len(self.raw_df))
        self.assertEqual(set(split.y_train.unique()).union(set(split.y_test.unique())), {0, 1})
        self.assertGreater(split.X_train.shape[1], len(FEATURE_COLUMNS))
        self.assertTrue(all("Student_ID" not in column for column in split.feature_names))
        self.assertIsNotNone(split.preprocessor)

    def test_prepare_raw_train_test_preserves_unencoded_features(self) -> None:
        split = self.preprocessor.prepare_raw_train_test(self.raw_df)

        self.assertEqual(len(split.X_train), 8000)
        self.assertEqual(len(split.X_test), 2000)
        self.assertEqual(split.X_train.columns.tolist(), FEATURE_COLUMNS)
        self.assertEqual(set(split.y_train.unique()).union(split.y_test.unique()), {0, 1})

    def test_transform_handles_unseen_categories(self) -> None:
        split = self.preprocessor.prepare_train_test(self.raw_df)

        sample = self.raw_df.head(1).copy()
        sample.loc[sample.index[0], "Education_Level"] = "Doctorate"
        sample.loc[sample.index[0], "Course_Name"] = "Quantum Mechanics"
        sample.loc[sample.index[0], "Learning_Style"] = "Mind Map"

        transformed = split.preprocessor.transform(sample[FEATURE_COLUMNS])

        ordinal_column = next(
            column for column in transformed.columns if ORDINAL_FEATURES[0] in column
        )
        self.assertEqual(transformed.loc[sample.index[0], ordinal_column], -1)

        course_columns = [
            column for column in transformed.columns if "Course_Name_" in column
        ]
        self.assertTrue(course_columns)
        self.assertTrue((transformed.loc[sample.index[0], course_columns] == 0).all())

    def test_target_labels_are_encoded(self) -> None:
        split = self.preprocessor.prepare_train_test(self.raw_df)

        self.assertTrue(pd.api.types.is_integer_dtype(split.y_train))
        self.assertEqual(set(split.y_train.unique()).union(set(split.y_test.unique())), {0, 1})
        self.assertIn(TARGET_COLUMN, self.raw_df.columns)


if __name__ == "__main__":
    unittest.main()
