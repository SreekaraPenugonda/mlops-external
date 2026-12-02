"""Data loading, splitting, and preprocessing for the Bank Marketing pipeline.

Responsibilities
----------------
* Load the raw UCI Bank Marketing dataset.
* Split into stratified train / test sets.
* Build a scikit-learn ``ColumnTransformer`` that imputes, encodes, and scales
  features in a single, serialisable object.
* Persist / load the fitted preprocessor with ``joblib`` so training and
  inference share identical transformations.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Tuple

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler, MinMaxScaler

TARGET_DEFAULT = "y"
RANDOM_STATE_DEFAULT = 42


# ---------------------------------------------------------------------------
# Loading & splitting
# ---------------------------------------------------------------------------
def load_data(path: str | Path) -> pd.DataFrame:
    """Load a CSV file into a DataFrame."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Raw data file not found: {path}")
    df = pd.read_csv(path)
    if df.shape[1] == 1:
        df = pd.read_csv(path, sep=";")
    if "deposit" in df.columns and "y" not in df.columns:
        df = df.rename(columns={"deposit": "y"})
    df = df.replace({"unknown": pd.NA, "Unknown": pd.NA, "": pd.NA})
    df = df.drop_duplicates()
    return df


# ---------------------------------------------------------------------------
# Preprocessor construction
# ---------------------------------------------------------------------------
def _get_imputer(strategy: str) -> SimpleImputer:
    if strategy == "constant":
        return SimpleImputer(strategy="constant", fill_value="missing")
    return SimpleImputer(strategy=strategy)


def _get_scaler(method: str):
    if method == "standard":
        return StandardScaler()
    if method == "minmax":
        return MinMaxScaler()
    if method == "none":
        return None
    raise ValueError(f"Unknown scale_method: {method}")


def build_preprocessor(
    X: pd.DataFrame,
    categorical_impute_strategy: str = "most_frequent",
    numeric_impute_strategy: str = "median",
    encode_method: str = "onehot",
    scale_method: str = "standard",
    handle_unknown: str = "ignore",
) -> ColumnTransformer:
    """Build a fitted-ready ColumnTransformer for bank marketing features.

    Numeric columns are imputed then scaled. Categorical columns are imputed
    then encoded (one-hot or ordinal). The transformer is *not* fitted here —
    call :func:`fit_preprocessor` or pass it into a Pipeline.
    """
    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = X.select_dtypes(exclude=["number"]).columns.tolist()

    # Numeric branch
    numeric_steps = [("imputer", _get_imputer(numeric_impute_strategy))]
    scaler = _get_scaler(scale_method)
    if scaler is not None:
        numeric_steps.append(("scaler", scaler))
    numeric_pipeline = Pipeline(steps=numeric_steps)

    # Categorical branch
    cat_steps = [("imputer", _get_imputer(categorical_impute_strategy))]
    if encode_method == "onehot":
        cat_steps.append(
            (
                "encoder",
                OneHotEncoder(handle_unknown=handle_unknown, sparse_output=False),
            )
        )
    elif encode_method == "ordinal":
        cat_steps.append(("encoder", OrdinalEncoder(handle_unknown=handle_unknown)))
    else:
        raise ValueError(f"Unknown encode_method: {encode_method}")
    categorical_pipeline = Pipeline(steps=cat_steps)

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("cat", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
        sparse_threshold=0,
    )
    return preprocessor


def fit_preprocessor(preprocessor: ColumnTransformer, X: pd.DataFrame) -> ColumnTransformer:
    """Fit the preprocessor on training data."""
    preprocessor.fit(X)
    return preprocessor


def transform_preprocessor(
    preprocessor: ColumnTransformer, X: pd.DataFrame
) -> pd.DataFrame:
    """Transform data and return a DataFrame with meaningful column names."""
    X_arr = preprocessor.transform(X)
    feature_names = preprocessor.get_feature_names_out()
    return pd.DataFrame(X_arr, columns=feature_names, index=X.index)


def save_preprocessor(preprocessor: ColumnTransformer, path: str | Path) -> None:
    """Persist the fitted preprocessor to disk."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessor, path)


def load_preprocessor(path: str | Path) -> ColumnTransformer:
    """Load a fitted preprocessor from disk."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Preprocessor file not found: {path}")
    return joblib.load(path)


def save_schema(X: pd.DataFrame, y: pd.Series, path: str | Path) -> None:
    """Persist a lightweight data schema (columns, dtypes, target classes)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    schema = {
        "feature_columns": X.columns.tolist(),
        "numeric_columns": X.select_dtypes(include=["number"]).columns.tolist(),
        "categorical_columns": X.select_dtypes(exclude=["number"]).columns.tolist(),
        "target": getattr(y, "name", "target"),
        "target_classes": sorted(y.astype(str).unique().tolist()),
        "dtypes": {col: str(dtype) for col, dtype in X.dtypes.items()},
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(schema, f, indent=2)


def split_data(
    df: pd.DataFrame,
    target: str = TARGET_DEFAULT,
    test_size: float = 0.2,
    random_state: int = RANDOM_STATE_DEFAULT,
    stratify: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Stratified train / test split returning X and y separately."""
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found in dataframe.")

    X = df.drop(columns=[target])
    y = df[target]

    stratify_arg = y if stratify else None
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_arg,
    )
    return X_train, X_test, y_train, y_test