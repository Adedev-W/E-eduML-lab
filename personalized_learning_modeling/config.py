"""Configuration objects for the model training pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field

from personalized_learning_preprocessing import PreprocessingConfig


@dataclass(slots=True)
class ModelTrainingConfig:
    """Tunable knobs for the training pipeline."""

    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    random_state: int = 42
    n_jobs: int = -1
    logistic_max_iter: int = 500
    random_forest_estimators: int = 150
    random_forest_max_depth: int | None = None
    xgb_n_estimators: int = 120
    xgb_learning_rate: float = 0.08
    xgb_max_depth: int = 4
    xgb_subsample: float = 0.9
    xgb_colsample_bytree: float = 0.9
    xgb_reg_lambda: float = 1.0
    svm_c: float = 1.0
    svm_gamma: str | float = "scale"
    svm_max_iter: int = -1
    svm_cache_size: int = 512
