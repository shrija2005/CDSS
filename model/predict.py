"""
model/predict.py
----------------
Loads the trained model and provides prediction functions used by both
the FastAPI backend and the Streamlit frontend.
"""

import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd
import numpy as np
import joblib

from utils.preprocessing import (
    engineer_features, clean_data, encode_categoricals,
    scale_features, ARTIFACTS_DIR, FEATURE_COLS,
)

# ─── Load artifacts once at module level (cached for performance) ─────────────
_MODEL_PATH = os.path.join(ARTIFACTS_DIR, "xgb_model.pkl")
_FEAT_COLS_PATH = os.path.join(ARTIFACTS_DIR, "feature_cols.pkl")

_model = None
_feature_cols = None


def _load_artifacts():
    """Lazy-load model and feature column list."""
    global _model, _feature_cols
    if _model is None:
        if not os.path.exists(_MODEL_PATH):
            raise FileNotFoundError(
                f"Model not found at {_MODEL_PATH}. "
                "Please run `python model/train.py` first."
            )
        _model = joblib.load(_MODEL_PATH)
        _feature_cols = joblib.load(_FEAT_COLS_PATH)
    return _model, _feature_cols


def predict_single(patient_dict: dict) -> dict:
    """
    Predict readmission risk for a single patient.

    Parameters
    ----------
    patient_dict : dict
        Raw patient features (same keys as raw dataset columns).
        Missing keys default to 0 / "Unknown".

    Returns
    -------
    dict with keys:
        prediction   : int (0 = low risk, 1 = high risk)
        probability  : float (probability of readmission)
        risk_label   : str ("HIGH RISK" | "LOW RISK")
        confidence   : str (e.g. "87.4%")
    """
    model, feature_cols = _load_artifacts()

    # Convert dict → single-row dataframe
    df = pd.DataFrame([patient_dict])

    # Run same preprocessing as training (fit=False → load saved encoders/scaler)
    df = engineer_features(df)
    df = clean_data(df)
    df = encode_categoricals(df, fit=False)
    df = scale_features(df, fit=False)

    # Align columns (fill missing features with 0)
    for col in feature_cols:
        if col not in df.columns:
            df[col] = 0
    df = df[feature_cols]

    prob = float(model.predict_proba(df)[0, 1])
    pred = int(prob >= 0.5)

    return {
        "prediction": pred,
        "probability": round(prob, 4),
        "risk_label": "HIGH RISK" if pred == 1 else "LOW RISK",
        "confidence": f"{prob * 100:.1f}%",
    }


def predict_batch(df_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Predict readmission risk for a batch of patients.

    Parameters
    ----------
    df_raw : DataFrame with raw patient features.

    Returns
    -------
    DataFrame with added columns: probability, prediction, risk_label.
    """
    model, feature_cols = _load_artifacts()

    df = df_raw.copy()
    df = engineer_features(df)
    df = clean_data(df)
    df = encode_categoricals(df, fit=False)
    df = scale_features(df, fit=False)

    for col in feature_cols:
        if col not in df.columns:
            df[col] = 0
    X = df[feature_cols]

    probs = model.predict_proba(X)[:, 1]
    preds = (probs >= 0.5).astype(int)

    result = df_raw.copy()
    result["probability"] = probs.round(4)
    result["prediction"] = preds
    result["risk_label"] = ["HIGH RISK" if p == 1 else "LOW RISK" for p in preds]

    return result


def get_model_and_features():
    """Helper used by explain.py to access model + feature list."""
    return _load_artifacts()
