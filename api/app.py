"""FastAPI inference service for the Bank Marketing model.

Endpoints
---------
GET  /health        - service + model availability
POST /predict       - subscription propensity (probability + class)
POST /predict/batch - batch scoring
GET  /schema        - expected input schema
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.preprocessing import load_preprocessor, transform_preprocessor
from src.feature_engineering import add_domain_features

app = FastAPI(
    title="Bank Marketing MLOps API",
    description="Predict term-deposit subscription propensity.",
    version="1.0.0",
)

# ---------------------------------------------------------------------------
# Globals (loaded at startup)
# ---------------------------------------------------------------------------
MODEL = None
PREPROCESSOR = None
SCHEMA: Dict[str, Any] = {}
FEATURE_COLUMNS: List[str] = []
SELECTED_FEATURES: List[str] = []


class BankRecord(BaseModel):
    """Single client record. Fields mirror the UCI Bank Marketing dataset."""
    age: Optional[float] = Field(None, example=42)
    job: Optional[str] = Field(None, example="blue-collar")
    marital: Optional[str] = Field(None, example="married")
    education: Optional[str] = Field(None, example="secondary")
    default: Optional[str] = Field(None, example="no")
    housing: Optional[str] = Field(None, example="yes")
    loan: Optional[str] = Field(None, example="no")
    contact: Optional[str] = Field(None, example="cellular")
    month: Optional[str] = Field(None, example="may")
    day_of_week: Optional[str] = Field(None, example="mon")
    duration: Optional[float] = Field(None, example=258)
    campaign: Optional[float] = Field(None, example=1)
    pdays: Optional[float] = Field(None, example=999)
    previous: Optional[float] = Field(None, example=0)
    poutcome: Optional[str] = Field(None, example="nonexistent")
    emp_var_rate: Optional[float] = Field(None, example=1.1)
    cons_price_idx: Optional[float] = Field(None, example=93.2)
    cons_conf_idx: Optional[float] = Field(None, example=-42.1)
    euribor3m: Optional[float] = Field(None, example=4.8)
    nr_employed: Optional[float] = Field(None, example=5100)


class PredictionResponse(BaseModel):
    prediction: int
    probability: float
    subscribed: bool


# ---------------------------------------------------------------------------
# Startup
# ---------------------------------------------------------------------------
@app.on_event("startup")
def _load_artifacts() -> None:
    global MODEL, PREPROCESSOR, SCHEMA, FEATURE_COLUMNS, SELECTED_FEATURES
    base = Path.cwd()
    model_path = base / "models" / "best_model.pkl"
    preprocessor_path = base / "models" / "preprocessor.pkl"
    schema_path = base / "artifacts" / "data_schema.json"

    if model_path.exists():
        MODEL = joblib.load(model_path)
    if preprocessor_path.exists():
        PREPROCESSOR = load_preprocessor(preprocessor_path)
    if schema_path.exists():
        with open(schema_path, "r", encoding="utf-8") as f:
            SCHEMA = json.load(f)
        FEATURE_COLUMNS = SCHEMA.get("feature_columns", [])
    selected_path = base / "artifacts" / "selected_features.json"
    if selected_path.exists():
        SELECTED_FEATURES = json.loads(selected_path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _record_to_dataframe(record: BankRecord) -> pd.DataFrame:
    data = record.model_dump(exclude_none=True)
    df = pd.DataFrame([data])
    # Ensure every expected feature column exists
    for col in FEATURE_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan
    df = df[FEATURE_COLUMNS] if FEATURE_COLUMNS else df
    return add_domain_features(df)


def _score_dataframe(df: pd.DataFrame) -> np.ndarray:
    df = add_domain_features(df)
    X = transform_preprocessor(PREPROCESSOR, df)
    if SELECTED_FEATURES:
        X = X[SELECTED_FEATURES]
    return MODEL.predict_proba(X)[:, 1]


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "model_loaded": MODEL is not None,
        "preprocessor_loaded": PREPROCESSOR is not None,
        "n_features": len(FEATURE_COLUMNS),
    }


@app.get("/schema")
def schema() -> Dict[str, Any]:
    return SCHEMA


@app.post("/predict", response_model=PredictionResponse)
def predict(record: BankRecord) -> PredictionResponse:
    if MODEL is None or PREPROCESSOR is None:
        raise HTTPException(status_code=503, detail="Model or preprocessor not loaded.")
    df = _record_to_dataframe(record)
    proba = float(_score_dataframe(df)[0])
    prediction = int(proba >= 0.5)
    return PredictionResponse(
        prediction=prediction,
        probability=round(proba, 4),
        subscribed=bool(prediction),
    )


@app.post("/predict/batch")
def predict_batch(records: List[BankRecord]) -> List[PredictionResponse]:
    if MODEL is None or PREPROCESSOR is None:
        raise HTTPException(status_code=503, detail="Model or preprocessor not loaded.")
    if not records:
        raise HTTPException(status_code=400, detail="No records provided.")
    df = pd.concat([_record_to_dataframe(r) for r in records], ignore_index=True)
    probas = _score_dataframe(df)
    predictions = (probas >= 0.5).astype(int)
    return [
        PredictionResponse(
            prediction=int(p),
            probability=round(float(prob), 4),
            subscribed=bool(p),
        )
        for p, prob in zip(predictions, probas)
    ]