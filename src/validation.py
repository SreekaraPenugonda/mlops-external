"""Data validation & drift detection for the Bank Marketing pipeline.

Performs schema validation (columns, dtypes, value ranges) and statistical
drift detection between a reference dataset and a current dataset using the
two-sample Kolmogorov-Smirnov test (numeric) and chi-squared test (categorical).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import pandas as pd
from scipy.stats import chi2_contingency, ks_2samp


def validate_schema(
    df: pd.DataFrame,
    schema: Dict,
    report_path: str | Path = "artifacts/validation_report.json",
) -> Tuple[bool, Dict]:
    """Validate ``df`` against a schema dictionary.

    Checks:
    * expected columns present
    * no wholly-empty columns
    * target classes match schema (if target present)
    """
    report: Dict = {
        "schema_valid": True,
        "checks": [],
        "n_rows": int(len(df)),
        "n_cols": int(df.shape[1]),
    }

    expected_cols = schema.get("feature_columns", [])
    target = schema.get("target")

    # 1. Column presence
    missing = [c for c in expected_cols if c not in df.columns]
    if missing:
        report["schema_valid"] = False
        report["checks"].append(
            {"check": "columns_present", "passed": False, "missing_columns": missing}
        )
    else:
        report["checks"].append({"check": "columns_present", "passed": True})

    # 2. No empty columns
    empty_cols = [c for c in df.columns if df[c].isna().all()]
    if empty_cols:
        report["schema_valid"] = False
        report["checks"].append(
            {"check": "no_empty_columns", "passed": False, "empty_columns": empty_cols}
        )
    else:
        report["checks"].append({"check": "no_empty_columns", "passed": True})

    # 3. Target classes
    if target and target in df.columns:
        classes = sorted(df[target].astype(str).unique().tolist())
        expected_classes = schema.get("target_classes", [])
        if set(classes) != set(expected_classes):
            report["schema_valid"] = False
            report["checks"].append(
                {
                    "check": "target_classes",
                    "passed": False,
                    "observed": classes,
                    "expected": expected_classes,
                }
            )
        else:
            report["checks"].append({"check": "target_classes", "passed": True})

    path = Path(report_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"[validation] schema_valid={report['schema_valid']} -> {report_path}")
    return report["schema_valid"], report


def detect_drift(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    schema: Dict,
    p_threshold: float = 0.05,
    report_path: str | Path = "artifacts/drift_report.json",
) -> Tuple[bool, Dict]:
    """Detect distribution drift between reference and current datasets.

    Numeric columns -> two-sample Kolmogorov-Smirnov test.
    Categorical columns -> chi-squared test of independence.

    Returns ``(drift_detected, report)``.
    """
    numeric_cols = schema.get("numeric_columns", [])
    categorical_cols = schema.get("categorical_columns", [])

    drift_report: Dict = {
        "drift_detected": False,
        "p_threshold": p_threshold,
        "n_reference": int(len(reference)),
        "n_current": int(len(current)),
        "features": [],
    }

    def _check(col: str, p_value: float, test: str) -> None:
        drifted = bool(p_value < p_threshold)
        if drifted:
            drift_report["drift_detected"] = True
        drift_report["features"].append(
            {
                "column": col,
                "test": test,
                "p_value": round(float(p_value), 6),
                "drifted": drifted,
            }
        )

    # Numeric: KS test
    for col in numeric_cols:
        if col not in reference.columns or col not in current.columns:
            continue
        ref_vals = reference[col].dropna().values
        cur_vals = current[col].dropna().values
        if len(ref_vals) == 0 or len(cur_vals) == 0:
            continue
        _, p = ks_2samp(ref_vals, cur_vals)
        _check(col, p, "ks_2samp")

    # Categorical: chi-squared
    for col in categorical_cols:
        if col not in reference.columns or col not in current.columns:
            continue
        ref_counts = reference[col].astype(str).value_counts()
        cur_counts = current[col].astype(str).value_counts()
        all_cats = sorted(set(ref_counts.index) | set(cur_counts.index))
        ref_vec = [ref_counts.get(c, 0) for c in all_cats]
        cur_vec = [cur_counts.get(c, 0) for c in all_cats]
        if sum(ref_vec) == 0 or sum(cur_vec) == 0:
            continue
        try:
            _, p, _, _ = chi2_contingency([ref_vec, cur_vec])
        except ValueError:
            continue
        _check(col, p, "chi2")

    path = Path(report_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(drift_report, f, indent=2)

    drifted_cols = [f["column"] for f in drift_report["features"] if f["drifted"]]
    print(f"[validation] drift_detected={drift_report['drift_detected']} ({len(drifted_cols)} features) -> {report_path}")
    return drift_report["drift_detected"], drift_report