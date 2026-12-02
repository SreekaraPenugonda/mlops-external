"""Command-line entry point for the Bank Marketing MLOps pipeline."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import pandas as pd
import uvicorn
import yaml

from src.feature_engineering import add_domain_features
from src.feature_selection import select_features
from src.preprocessing import (
    build_preprocessor,
    fit_preprocessor,
    load_data,
    save_schema,
    split_data,
    transform_preprocessor,
)
from src.train import train_model
from src.evaluate import evaluate_model
from src.validation import detect_drift, validate_schema


def load_config(path: str = "config/config.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def prepare_data(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    raw_path = Path(cfg["data"]["raw_path"])
    if not raw_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {raw_path}. Copy banking.csv to {raw_path}"
        )

    df = add_domain_features(load_data(raw_path), cfg["feature_engineering"])
    X_train, X_test, y_train, y_test = split_data(
        df,
        target=cfg["project"]["target"],
        test_size=cfg["project"]["test_size"],
        random_state=cfg["project"]["random_state"],
    )

    y_train = y_train.map(lambda v: 1 if str(v).lower() in {"1", "yes", "true"} else 0)
    y_test = y_test.map(lambda v: 1 if str(v).lower() in {"1", "yes", "true"} else 0)
    y_train.name = cfg["project"]["target"]
    y_test.name = cfg["project"]["target"]

    train_path = Path(cfg["data"]["train_path"])
    test_path = Path(cfg["data"]["test_path"])
    train_path.parent.mkdir(parents=True, exist_ok=True)
    pd.concat([X_train, y_train], axis=1).to_csv(train_path, index=False)
    pd.concat([X_test, y_test], axis=1).to_csv(test_path, index=False)

    save_schema(X_train, y_train, cfg["data"]["schema_path"])
    print(f"[data] train={len(X_train)} test={len(X_test)}")
    return X_train, X_test, y_train, y_test


def train(cfg: dict) -> None:
    X_train, X_test, y_train, y_test = prepare_data(cfg)

    prep_cfg = cfg["preprocessing"]
    preprocessor = build_preprocessor(
        X_train,
        categorical_impute_strategy=prep_cfg["categorical_impute_strategy"],
        numeric_impute_strategy=prep_cfg["numeric_impute_strategy"],
        encode_method=prep_cfg["encode_method"],
        scale_method=prep_cfg["scale_method"],
        handle_unknown=prep_cfg["handle_unknown"],
    )
    preprocessor = fit_preprocessor(preprocessor, X_train)
    X_train_t = transform_preprocessor(preprocessor, X_train)
    X_test_t = transform_preprocessor(preprocessor, X_test)

    sel_cfg = cfg["feature_selection"]
    X_train_s, X_test_s, selected = select_features(
        X_train_t,
        y_train,
        X_test_t,
        method=sel_cfg["method"],
        k=sel_cfg["k_features"],
    )

    selected_path = Path("artifacts/selected_features.json")
    selected_path.parent.mkdir(parents=True, exist_ok=True)
    selected_path.write_text(json.dumps(selected, indent=2), encoding="utf-8")

    train_model(
        X_train_s,
        y_train,
        X_test_s,
        y_test,
        preprocessor,
        cfg,
        model_dir="models",
    )


def evaluate(cfg: dict) -> None:
    test_path = Path(cfg["data"]["test_path"])
    if not test_path.exists():
        _, X_test, _, y_test = prepare_data(cfg)
    else:
        test_df = pd.read_csv(test_path)
        X_test = test_df.drop(columns=[cfg["project"]["target"]])
        y_test = test_df[cfg["project"]["target"]]

    model_path = Path("models/best_model.pkl")
    if not model_path.exists():
        raise FileNotFoundError("Model not found. Run: python main.py train")

    import joblib
    model = joblib.load(model_path)
    evaluate_model(
        model,
        X_test,
        y_test,
        preprocessor_path="models/preprocessor.pkl",
        artifacts_dir="artifacts",
        threshold=cfg["model"]["decision_threshold"],
    )


def validate(cfg: dict) -> None:
    raw_path = Path(cfg["data"]["raw_path"])
    df = add_domain_features(load_data(raw_path), cfg["feature_engineering"])
    with open(cfg["data"]["schema_path"], "r", encoding="utf-8") as f:
        schema = json.load(f)
    validate_schema(df, schema, cfg["data"]["validation_report_path"])

    train_df = pd.read_csv(cfg["data"]["train_path"])
    test_df = pd.read_csv(cfg["data"]["test_path"])
    detect_drift(
        train_df,
        test_df,
        schema,
        report_path=cfg["data"]["drift_report_path"],
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Bank Marketing MLOps pipeline")
    parser.add_argument(
        "command",
        nargs="?",
        default="all",
        choices=["data", "features", "train", "evaluate", "validate", "serve", "all"],
    )
    args = parser.parse_args()
    cfg = load_config()

    if args.command in {"data", "features", "all"}:
        prepare_data(cfg)
    if args.command in {"train", "all"}:
        train(cfg)
    if args.command in {"evaluate", "all"}:
        evaluate(cfg)
    if args.command in {"validate", "all"}:
        validate(cfg)
    if args.command == "serve":
        uvicorn.run(
            "api.app:app",
            host=cfg["api"]["host"],
            port=cfg["api"]["port"],
            reload=False,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
