"""Configuration objects for the preprocessing pipeline."""

from dataclasses import dataclass


@dataclass(slots=True)
class PreprocessingConfig:
    """Tunable knobs for the dataset preprocessing pipeline."""

    test_size: float = 0.2
    random_state: int = 42
    shuffle: bool = True
    stratify: bool = True
    scale_numeric: bool = True
