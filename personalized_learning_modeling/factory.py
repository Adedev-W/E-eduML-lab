"""Factory for the training models used in the project."""

from __future__ import annotations

from collections.abc import Mapping

import pandas as pd
from sklearn.base import ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

from .config import ModelTrainingConfig
from .constants import MODEL_NAMES

try:  # pragma: no cover - import availability depends on environment
    from xgboost import XGBClassifier
except ImportError:  # pragma: no cover - surfaced as a clear runtime error
    XGBClassifier = None  # type: ignore[assignment]


class ModelFactory:
    """Build the canonical model set for the personalized learning dataset."""

    def __init__(self, config: ModelTrainingConfig | None = None) -> None:
        self.config = config or ModelTrainingConfig()

    def create_models(
        self,
        y_train: pd.Series,
        *,
        use_class_weights: bool = True,
    ) -> Mapping[str, ClassifierMixin]:
        """Create all model instances, optionally enabling class weighting."""

        class_weight = "balanced" if use_class_weights else None

        return {
            MODEL_NAMES[0]: LogisticRegression(
                solver="lbfgs",
                max_iter=self.config.logistic_max_iter,
                class_weight=class_weight,
                random_state=self.config.random_state,
            ),
            MODEL_NAMES[1]: RandomForestClassifier(
                n_estimators=self.config.random_forest_estimators,
                max_depth=self.config.random_forest_max_depth,
                class_weight=class_weight,
                n_jobs=self.config.n_jobs,
                random_state=self.config.random_state,
            ),
            MODEL_NAMES[2]: self._create_xgboost(y_train, use_class_weights),
            MODEL_NAMES[3]: SVC(
                kernel="rbf",
                C=self.config.svm_c,
                gamma=self.config.svm_gamma,
                class_weight=class_weight,
                probability=False,
                max_iter=self.config.svm_max_iter,
                cache_size=self.config.svm_cache_size,
                random_state=self.config.random_state,
            ),
        }

    def _create_xgboost(
        self,
        y_train: pd.Series,
        use_class_weights: bool,
    ) -> ClassifierMixin:
        if XGBClassifier is None:
            raise ImportError(
                "xgboost is required for the XGBoost model. "
                "Install project dependencies with `pip install -r requirements.txt`."
            )

        positive_count = int((y_train == 1).sum())
        negative_count = int((y_train == 0).sum())
        scale_pos_weight = (
            negative_count / positive_count
            if use_class_weights and positive_count
            else 1.0
        )

        return XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            n_estimators=self.config.xgb_n_estimators,
            learning_rate=self.config.xgb_learning_rate,
            max_depth=self.config.xgb_max_depth,
            subsample=self.config.xgb_subsample,
            colsample_bytree=self.config.xgb_colsample_bytree,
            reg_lambda=self.config.xgb_reg_lambda,
            scale_pos_weight=scale_pos_weight,
            tree_method="hist",
            n_jobs=self.config.n_jobs,
            random_state=self.config.random_state,
            verbosity=0,
        )
