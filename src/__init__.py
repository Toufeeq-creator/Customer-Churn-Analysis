"""Customer churn analysis package."""

from src.data import generate_churn_data
from src.model import CATEGORICAL, NUMERIC, TARGET, build_pipeline, train_model

__all__ = [
    "CATEGORICAL",
    "NUMERIC",
    "TARGET",
    "build_pipeline",
    "generate_churn_data",
    "train_model",
]
