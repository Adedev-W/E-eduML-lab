"""Constants used by the model training package."""

CLASS_LABELS = [0, 1]

CLASS_DISPLAY_NAMES = [
    "No Dropout",
    "Dropout",
]

MODEL_NAMES = (
    "Logistic Regression",
    "Random Forest",
    "XGBoost",
    "SVM (RBF)",
)

METRIC_KEYS = (
    "accuracy",
    "balanced_accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc",
    "pr_auc",
)
