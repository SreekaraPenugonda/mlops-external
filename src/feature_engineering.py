"""Feature engineering for the Bank Marketing pipeline.

Adds domain-driven transformations (age groups, duration bins, campaign
intensity, economic index, interactions) and splits the dataframe into X / y.
"""

from __future__ import annotations

from typing import Tuple

import pandas as pd

TARGET_DEFAULT = "y"


def add_domain_features(df: pd.DataFrame, cfg: dict | None = None) -> pd.DataFrame:
    """Create interpretable, domain-specific features from raw bank data.

    Parameters
    ----------
    df : pd.DataFrame
        Raw bank marketing dataframe.
    cfg : dict, optional
        Feature-engineering config section from ``config.yaml``.

    Returns
    -------
    pd.DataFrame
        Copy of ``df`` with engineered features appended.
    """
    cfg = cfg or {}
    df = df.copy()

    if {"previous", "campaign"}.issubset(df.columns):
        df["Previous_Contact_Ratio"] = df["previous"].fillna(0) / (
            df["campaign"].fillna(0) + df["previous"].fillna(0)
        ).replace(0, 1)

    # --- Age groups ---------------------------------------------------------
    if cfg.get("create_age_group", True) and "age" in df.columns:
        bins = [0, 25, 40, 60, 120]
        labels = ["young", "adult", "middle_aged", "senior"]
        df["age_group"] = pd.cut(df["age"], bins=bins, labels=labels, include_lowest=True)

    # --- Duration bins ------------------------------------------------------
    if cfg.get("create_duration_bin", True) and "duration" in df.columns:
        bins = [0, 60, 300, 900, 3600, float("inf")]
        labels = ["very_short", "short", "medium", "long", "very_long"]
        df["duration_bin"] = pd.cut(
            df["duration"], bins=bins, labels=labels, include_lowest=True
        )

    # --- Campaign intensity -------------------------------------------------
    if cfg.get("create_campaign_intensity", True):
        if {"campaign", "pdays"}.issubset(df.columns):
            # pdays == 999 means client was not previously contacted
            prev_contacted = (df["pdays"] != 999).astype(int)
            df["campaign_intensity"] = df["campaign"] / (1 + prev_contacted)
        elif "campaign" in df.columns:
            df["campaign_intensity"] = df["campaign"].astype(float)

    # --- Economic index -----------------------------------------------------
    if cfg.get("create_economic_index", True):
        econ_cols = [
            c
            for c in [
                "emp.var.rate", "emp_var_rate",
                "cons.price.idx", "cons_price_idx",
                "cons.conf.idx", "cons_conf_idx",
                "euribor3m", "nr.employed", "nr_employed",
            ]
            if c in df.columns
        ]
        if econ_cols:
            df["economic_index"] = df[econ_cols].mean(axis=1)

    # --- Interaction features -----------------------------------------------
    if cfg.get("interaction_features", True):
        if {"marital", "default"}.issubset(df.columns):
            df["marital_default"] = df["marital"].astype(str) + "_" + df["default"].astype(str)
        if {"job", "default"}.issubset(df.columns):
            df["job_default"] = df["job"].astype(str) + "_" + df["default"].astype(str)

    return df


def prepare_xy(df: pd.DataFrame, target: str = TARGET_DEFAULT) -> Tuple[pd.DataFrame, pd.Series]:
    """Split a dataframe into features (X) and target (y)."""
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found in dataframe.")
    X = df.drop(columns=[target])
    y = df[target]
    return X, y