"""Bank Marketing MLOps pipeline source package."""

__version__ = "1.0.0"
__project__ = "bank_marketing_mlops"

from .preprocessing import load_data, split_data, build_preprocessor, save_preprocessor, load_preprocessor
from .feature_engineering import add_domain_features, prepare_xy
from .feature_selection import select_features
from .train import train_model
from .evaluate import evaluate_model
from .validation import validate_schema, detect_drift

__all__ = [
    "load_data",
    "split_data",
    "build_preprocessor",
    "save_preprocessor",
    "load_preprocessor",
    "add_domain_features",
    "prepare_xy",
    "select_features",
    "train_model",
    "evaluate_model",
    "validate_schema",
    "detect_drift",
]