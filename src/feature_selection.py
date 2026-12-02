"""Feature selection for the Bank Marketing pipeline.

Supports mutual-information, chi-squared, and recursive feature elimination.
Returns transformed train / test matrices plus the selected feature names so
downstream steps remain fully auditable.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.feature_selection import (
    SelectKBest,
    chi2,
    mutual_info_classif,
    RFE,
)
from sklearn.linear_model import LogisticRegression


def select_features(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    method: str = "mutual_info",
    k: int = 25,
) -> Tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Select the top-k features for the training and test sets.

    Parameters
    ----------
    X_train, X_test : pd.DataFrame
        Feature matrices (must already be encoded / scaled numerically).
    y_train : pd.Series
        Training target.
    method : str
        One of ``mutual_info``, ``chi2``, ``rfe``, or ``none``.
    k : int
        Number of features to retain.

    Returns
    -------
    X_train_sel, X_test_sel, selected_features
    """
    k = int(k)
    if k <= 0 or method == "none":
        return X_train, X_test, X_train.columns.tolist()

    k = min(k, X_train.shape[1])
    y_bin = y_train.astype(int) if not np.issubdtype(y_train.dtype, np.number) else y_train

    if method == "mutual_info":
        selector = SelectKBest(score_func=mutual_info_classif, k=k)
    elif method == "chi2":
        # chi2 requires non-negative features
        X_train_in = X_train.clip(lower=0)
        X_test_in = X_test.clip(lower=0)
        selector = SelectKBest(score_func=chi2, k=k)
        selector.fit(X_train_in, y_bin)
        mask = selector.get_support()
        selected_features = X_train.columns[mask].tolist()
        return X_train[selected_features], X_test[selected_features], selected_features
    elif method == "rfe":
        estimator = LogisticRegression(max_iter=5000, solver="lbfgs")
        selector = RFE(estimator, n_features_to_select=k)
    else:
        raise ValueError(f"Unknown feature selection method: {method}")

    selector.fit(X_train, y_bin)
    mask = selector.get_support()
    selected_features = X_train.columns[mask].tolist()
    return X_train[selected_features], X_test[selected_features], selected_features