"""Clean OOP preprocessing pipeline for the personalized learning dataset."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Self

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from .config import PreprocessingConfig
from .constants import (
    FEATURE_COLUMNS,
    NOMINAL_FEATURES,
    NUMERIC_FEATURES,
    ORDINAL_CATEGORIES,
    ORDINAL_FEATURES,
    REQUIRED_COLUMNS,
    TARGET_COLUMN,
    TARGET_MAPPING,
)


@dataclass(slots=True)
class PreprocessedSplit:
    """Container for the fully prepared train/test data."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    preprocessor: ColumnTransformer
    feature_names: list[str]
    target_mapping: dict[str, int]


@dataclass(slots=True)
class RawDatasetSplit:
    """Container for a normalized split before model-specific preprocessing."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    target_mapping: dict[str, int]


class PersonalizedLearningPreprocessor:
    """Dataset-specific preprocessing helper built on top of scikit-learn."""

    def __init__(self, config: PreprocessingConfig | None = None) -> None:
        self.config = config or PreprocessingConfig()
        self.preprocessor_: ColumnTransformer | None = None
        self.feature_names_: list[str] | None = None
        self.is_fitted_: bool = False

    @staticmethod
    def load_dataset(csv_path: str | Path) -> pd.DataFrame:
        """Load the dataset from CSV into a pandas DataFrame."""

        path = Path(csv_path)
        if not path.exists():
            raise FileNotFoundError(f"Dataset file not found: {path}")
        return pd.read_csv(path)

    def validate_schema(self, df: pd.DataFrame, *, require_target: bool = False) -> None:
        """Validate the expected dataset schema before preprocessing."""

        required_columns = REQUIRED_COLUMNS if require_target else FEATURE_COLUMNS
        missing_columns = [column for column in required_columns if column not in df.columns]
        if missing_columns:
            raise ValueError(
                "Dataset is missing required columns: " + ", ".join(missing_columns)
            )

        if require_target:
            self._validate_target_values(df[TARGET_COLUMN])

    def fit(self, df: pd.DataFrame) -> Self:
        """Fit the preprocessing pipeline on feature data."""

        normalized_features = self._normalize_features(df)
        self.preprocessor_ = self._build_preprocessor()
        self.preprocessor_.fit(normalized_features)
        self.feature_names_ = list(self.preprocessor_.get_feature_names_out())
        self.is_fitted_ = True
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform feature data into a model-ready DataFrame."""

        self._ensure_fitted()
        normalized_features = self._normalize_features(df)
        transformed = self.preprocessor_.transform(normalized_features)
        return self._as_dataframe(transformed, normalized_features.index)

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fit on the input data and immediately transform it."""

        self.fit(df)
        return self.transform(df)

    def prepare_train_test(self, data: str | Path | pd.DataFrame) -> PreprocessedSplit:
        """
        Load, validate, split, fit, and transform the dataset in one step.

        This is the main entry point for the project.
        """

        raw_split = self.prepare_raw_train_test(data)

        self.fit(raw_split.X_train)
        X_train = self.transform(raw_split.X_train)
        X_test = self.transform(raw_split.X_test)

        return PreprocessedSplit(
            X_train=X_train,
            X_test=X_test,
            y_train=raw_split.y_train,
            y_test=raw_split.y_test,
            preprocessor=self._require_preprocessor(),
            feature_names=list(self.feature_names_ or X_train.columns.tolist()),
            target_mapping=TARGET_MAPPING.copy(),
        )

    def prepare_raw_train_test(self, data: str | Path | pd.DataFrame) -> RawDatasetSplit:
        """Normalize and split data without fitting feature transformations."""

        raw_df = self.load_dataset(data) if isinstance(data, (str, Path)) else data.copy()
        features, target = self._normalize_raw_dataset(raw_df)
        stratify_target = target if self.config.stratify else None
        X_train, X_test, y_train, y_test = train_test_split(
            features,
            target,
            test_size=self.config.test_size,
            random_state=self.config.random_state,
            shuffle=self.config.shuffle,
            stratify=stratify_target,
        )

        return RawDatasetSplit(
            X_train=X_train,
            X_test=X_test,
            y_train=y_train,
            y_test=y_test,
            target_mapping=TARGET_MAPPING.copy(),
        )

    def get_feature_names(self) -> list[str]:
        """Return the fitted output feature names."""

        self._ensure_fitted()
        return list(self.feature_names_ or [])

    def _normalize_raw_dataset(self, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
        self.validate_schema(df, require_target=True)

        features = self._normalize_features(df)
        target_series = df[TARGET_COLUMN].astype("string")
        unexpected_targets = sorted(set(target_series.dropna().tolist()) - set(TARGET_MAPPING))
        if unexpected_targets:
            raise ValueError(
                "Target column contains unsupported labels: "
                + ", ".join(unexpected_targets)
            )

        target = target_series.map(TARGET_MAPPING).astype("int64")
        return features, target

    def _normalize_features(self, df: pd.DataFrame) -> pd.DataFrame:
        self.validate_schema(df, require_target=False)

        features = df.loc[:, FEATURE_COLUMNS].copy()
        for column in NUMERIC_FEATURES:
            features[column] = pd.to_numeric(features[column], errors="raise")

        for column in [*NOMINAL_FEATURES, *ORDINAL_FEATURES]:
            features[column] = features[column].astype("string")

        return features

    def _build_preprocessor(self) -> ColumnTransformer:
        numeric_steps: list[tuple[str, object]] = [
            ("imputer", SimpleImputer(strategy="median")),
        ]
        if self.config.scale_numeric:
            numeric_steps.append(("scaler", StandardScaler()))

        numeric_pipeline = Pipeline(numeric_steps)
        nominal_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "encoder",
                    OneHotEncoder(
                        handle_unknown="ignore",
                        sparse_output=False,
                    ),
                ),
            ]
        )
        ordinal_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "encoder",
                    OrdinalEncoder(
                        categories=[ORDINAL_CATEGORIES[column] for column in ORDINAL_FEATURES],
                        handle_unknown="use_encoded_value",
                        unknown_value=-1,
                        dtype=np.int64,
                    ),
                ),
            ]
        )

        preprocessor = ColumnTransformer(
            transformers=[
                ("numeric", numeric_pipeline, NUMERIC_FEATURES),
                ("nominal", nominal_pipeline, NOMINAL_FEATURES),
                ("ordinal", ordinal_pipeline, ORDINAL_FEATURES),
            ],
            remainder="drop",
            verbose_feature_names_out=True,
        )
        preprocessor.set_output(transform="pandas")
        return preprocessor

    def _validate_target_values(self, target: pd.Series) -> None:
        if target.isna().any():
            raise ValueError("Target column contains missing values.")

        values = target.astype("string").tolist()
        unexpected = sorted(set(values) - set(TARGET_MAPPING))
        if unexpected:
            raise ValueError(
                "Target column contains unsupported labels: " + ", ".join(unexpected)
            )

    def _as_dataframe(self, transformed: object, index: pd.Index) -> pd.DataFrame:
        if isinstance(transformed, pd.DataFrame):
            result = transformed.copy()
            result.index = index
            return result

        feature_names = self.feature_names_ or list(self._require_preprocessor().get_feature_names_out())
        return pd.DataFrame(transformed, index=index, columns=feature_names)

    def _ensure_fitted(self) -> None:
        if not self.is_fitted_ or self.preprocessor_ is None:
            raise RuntimeError("Preprocessor has not been fitted yet.")

    def _require_preprocessor(self) -> ColumnTransformer:
        self._ensure_fitted()
        assert self.preprocessor_ is not None
        return self.preprocessor_
