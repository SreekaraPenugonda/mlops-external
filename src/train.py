"""Model training for the Bank Marketing pipeline.

Trains a configured classifier inside an MLflow run, logs parameters, metrics
and the model artifact, performs cross-validation, and persists the best model
and preprocessor to ``models/`` for inference.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier

from .preprocessing import build_preprocessor, fit_preprocessor, save_preprocessor
from .feature_selection import select_features


def _build_model(model_cfg: Dict[str, Any], random_state: int) -> BaseEstimator:
    name = model_cfg.get("name", "random_forest").lower()
    if name == "mlp":
        params = model_cfg.get("mlp", {})
        hidden = tuple(params.get("hidden_layer_sizes", [128, 64]))
        return MLPClassifier(
            hidden_layer_sizes=hidden,
            activation=params.get("activation", "relu"),
            solver=params.get("solver", "adam"),
            alpha=params.get("alpha", 0.0001),
            batch_size=params.get("batch_size", 128),
            learning_rate_init=params.get("learning_rate_init", 0.001),
            max_iter=params.get("max_iter", 300),
            early_stopping=params.get("early_stopping", True),
            validation_fraction=params.get("validation_fraction", 0.1),
            random_state=random_state,
        )
    if name == "random_forest":
        params = model_cfg.get("random_forest", {})
        return RandomForestClassifier(
            n_estimators=params.get("n_estimators", 400),
            max_depth=params.get("max_depth", 12),
            min_samples_leaf=params.get("min_samples_leaf", 5),
            min_samples_split=params.get("min_samples_split", 10),
            max_features=params.get("max_features", "sqrt"),
            class_weight=params.get("class_weight", "balanced_subsample"),
            n_jobs=params.get("n_jobs", -1),
            bootstrap=params.get("bootstrap", True),
            random_state=random_state,
        )
    if name == "logistic_regression":
        params = model_cfg.get("logistic_regression", {})
        return LogisticRegression(
            C=params.get("C", 1.0),
            max_iter=params.get("max_iter", 5000),
            class_weight=params.get("class_weight", "balanced"),
            n_jobs=params.get("n_jobs", -1),
            solver=params.get("solver", "lbfgs"),
            random_state=random_state,
        )
    raise ValueError(f"Unsupported model name: {name}")


def train_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    preprocessor,
    cfg: Dict[str, Any],
    model_dir: str | Path = "models",
) -> Tuple[BaseEstimator, Dict[str, Any]]:
    """Train, validate, log to MLflow, and persist the model.

    Returns the fitted model and a metrics dictionary.
    """
    model_cfg = cfg.get("model", {})
    mlflow_cfg = cfg.get("mlflow", {})
    project_cfg = cfg.get("project", {})

    random_state = project_cfg.get("random_state", 42)
    cv_folds = project_cfg.get("cv_folds", 5)
    scoring = project_cfg.get("scoring", "roc_auc")
    threshold = model_cfg.get("decision_threshold", 0.5)

    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)

    mlflow.set_tracking_uri(mlflow_cfg.get("tracking_uri", "sqlite:///mlflow.db"))
    mlflow.set_experiment(mlflow_cfg.get("experiment_name", "bank_marketing"))

    with mlflow.start_run(run_name="bank_marketing_train") as run:
        # Log config parameters
        mlflow.log_params(
            {
                "model_name": model_cfg.get("name"),
                "cv_folds": cv_folds,
                "scoring": scoring,
                "decision_threshold": threshold,
                **{
                    f"rf_{k}": v
                    for k, v in model_cfg.get("random_forest", {}).items()
                },
                **{
                    f"lr_{k}": v
                    for k, v in model_cfg.get("logistic_regression", {}).items()
                },
                **{
                    f"mlp_{k}": v
                    for k, v in model_cfg.get("mlp", {}).items()
                },
            }
        )

        # Cross-validation on training data
        model = _build_model(model_cfg, random_state)
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
        cv_scores = cross_val_score(
            model, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1
        )
        cv_mean = float(cv_scores.mean())
        cv_std = float(cv_scores.std())
        mlflow.log_metric("cv_mean", cv_mean)
        mlflow.log_metric("cv_std", cv_std)

        # Fit on full training data
        model.fit(X_train, y_train)

        # Evaluate on hold-out test set
        y_proba = model.predict_proba(X_test)[:, 1]
        y_pred = (y_proba >= threshold).astype(int)
        test_auc = float(roc_auc_score(y_test, y_proba))

        metrics = {
            "cv_mean": cv_mean,
            "cv_std": cv_std,
            "test_auc": test_auc,
            "test_size": len(y_test),
            "train_size": len(y_train),
            "n_features": X_train.shape[1],
        }
        mlflow.log_metrics(metrics)

        # Log model artifact
        if model_cfg.get("name", "").lower() == "mlp":
            mlflow.sklearn.log_model(
                model,
                artifact_path="model",
                skops_trusted_types=[
                    "sklearn.neural_network._stochastic_optimizers.AdamOptimizer"
                ],
            )
        else:
            mlflow.sklearn.log_model(model, artifact_path="model")
        if mlflow_cfg.get("register_model", False):
            mlflow.register_model(
                f"runs:/{run.info.run_id}/model",
                mlflow_cfg.get("model_name", "bank_marketing_best_model"),
            )

        run_id = run.info.run_id

    # Persist model + preprocessor for the API
    model_path = model_dir / "best_model.pkl"
    preprocessor_path = model_dir / "preprocessor.pkl"
    joblib.dump(model, model_path)
    save_preprocessor(preprocessor, preprocessor_path)

    print(f"[train] MLflow run_id={run_id}")
    print(f"[train] CV {scoring} = {cv_mean:.4f} +/- {cv_std:.4f}")
    print(f"[train] Test ROC-AUC = {test_auc:.4f}")
    print(f"[train] Model saved -> {model_path}")
    print(f"[train] Preprocessor saved -> {preprocessor_path}")

    return model, metrics