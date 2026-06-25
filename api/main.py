"""
api/main.py
-----------
FastAPI backend exposing clinical decision support endpoints.

Endpoints:
  GET  /              → health check
  POST /predict       → readmission risk prediction
  POST /explain       → SHAP explanation for a single patient
  GET  /schema        → example input schema
"""

import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional
import traceback

from model.predict import predict_single
from model.explain import explain_single

# ─── App setup ────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Clinical Decision Support System (CDSS)",
    description=(
        "Predicts 30-day hospital readmission risk using XGBoost + SHAP. "
        "Built on the UCI Diabetes 130-US Hospitals dataset."
    ),
    version="1.0.0",
    docs_url="/docs",    # Swagger UI at /docs
    redoc_url="/redoc",  # ReDoc at /redoc
)


@app.on_event("startup")
def train_model_if_missing():
    """
    Cloud platforms like Render run a single `uvicorn` process — there's no
    separate training step like in docker-compose. So on startup, train the
    model automatically if no saved model artifact is found yet. This makes
    the very first deploy a bit slower (a few minutes) but every subsequent
    boot is instant since the artifact persists in the container's disk
    for the life of that instance.
    """
    from utils.preprocessing import ARTIFACTS_DIR
    model_path = os.path.join(ARTIFACTS_DIR, "xgb_model.pkl")
    if not os.path.exists(model_path):
        print("[STARTUP] No trained model found — training now (first boot only)...")
        from model.train import train
        train()
        print("[STARTUP] Training complete. Model ready to serve.")
    else:
        print("[STARTUP] Trained model found — skipping training.")


# Allow Streamlit frontend (running on port 8501) to call the API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─── Request / Response schemas ───────────────────────────────────────────────

EXAMPLE_PATIENT = {
    "race": "Caucasian",
    "gender": "Female",
    "age": "[70-80)",
    "admission_type_id": 1,
    "discharge_disposition_id": 1,
    "admission_source_id": 7,
    "time_in_hospital": 7,
    "num_lab_procedures": 55,
    "num_procedures": 2,
    "num_medications": 20,
    "number_outpatient": 1,
    "number_emergency": 2,
    "number_inpatient": 3,
    "number_diagnoses": 9,
    "max_glu_serum": "None",
    "A1Cresult": ">8",
    "metformin": "Steady",
    "insulin": "Up",
    "change": "Ch",
    "diabetesMed": "Yes",
}


class PatientInput(BaseModel):
    """
    Patient features for readmission prediction.
    All fields optional — missing ones are filled with dataset defaults.
    """
    # Demographics
    race: Optional[str] = Field("Caucasian", description="Patient race")
    gender: Optional[str] = Field("Female", description="Patient gender")
    age: Optional[str] = Field("[50-60)", description="Age bracket (e.g. '[50-60)')")

    # Admission info
    admission_type_id: Optional[int] = Field(1, ge=1, le=8)
    discharge_disposition_id: Optional[int] = Field(1, ge=1, le=29)
    admission_source_id: Optional[int] = Field(7, ge=1, le=25)

    # Hospital stay
    time_in_hospital: Optional[int] = Field(3, ge=1, le=14, description="Days in hospital")
    num_lab_procedures: Optional[int] = Field(40, ge=0, description="# lab procedures")
    num_procedures: Optional[int] = Field(1, ge=0)
    num_medications: Optional[int] = Field(15, ge=0)
    number_outpatient: Optional[int] = Field(0, ge=0, description="Prior outpatient visits")
    number_emergency: Optional[int] = Field(0, ge=0, description="Prior emergency visits")
    number_inpatient: Optional[int] = Field(0, ge=0, description="Prior inpatient visits")
    number_diagnoses: Optional[int] = Field(7, ge=1)

    # Lab results
    max_glu_serum: Optional[str] = Field("None", description="Max glucose serum result")
    A1Cresult: Optional[str] = Field("None", description="HbA1c result")

    # Medications
    metformin: Optional[str] = Field("No", description="Metformin: No/Steady/Up/Down")
    insulin: Optional[str] = Field("No", description="Insulin: No/Steady/Up/Down")
    change: Optional[str] = Field("No", description="Medication change: Ch/No")
    diabetesMed: Optional[str] = Field("Yes", description="On diabetes medication: Yes/No")

    model_config = {
        "json_schema_extra": {"example": EXAMPLE_PATIENT}
    }


class PredictionResponse(BaseModel):
    prediction: int
    probability: float
    risk_label: str
    confidence: str
    message: str


class ExplainResponse(BaseModel):
    base_value: float
    prediction_prob: float
    top_features: list
    message: str


# ─── Endpoints ────────────────────────────────────────────────────────────────

@app.get("/", tags=["Health"])
def root():
    """Health check endpoint."""
    return {
        "status": "running",
        "service": "CDSS API",
        "version": "1.0.0",
        "endpoints": ["/predict", "/explain", "/schema", "/docs"],
    }


@app.get("/schema", tags=["Info"])
def get_schema():
    """Returns an example patient input with field descriptions."""
    return EXAMPLE_PATIENT


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
def predict(patient: PatientInput):
    """
    Predict 30-day readmission risk for a patient.

    Returns:
    - prediction: 0 (low risk) or 1 (high risk)
    - probability: readmission probability (0–1)
    - risk_label: "HIGH RISK" or "LOW RISK"
    - confidence: formatted probability string
    - message: clinical advisory message
    """
    try:
        patient_dict = patient.model_dump()
        result = predict_single(patient_dict)

        # Clinical advisory message
        if result["prediction"] == 1:
            msg = (
                "⚠️ HIGH RISK: This patient has an elevated probability of readmission "
                "within 30 days. Consider enhanced discharge planning, follow-up "
                "scheduling, and medication reconciliation."
            )
        else:
            msg = (
                "✅ LOW RISK: Standard discharge protocols appear appropriate. "
                "Routine follow-up is recommended."
            )

        return PredictionResponse(
            prediction=result["prediction"],
            probability=result["probability"],
            risk_label=result["risk_label"],
            confidence=result["confidence"],
            message=msg,
        )

    except FileNotFoundError as e:
        raise HTTPException(
            status_code=503,
            detail=f"Model not loaded. Run training first: {str(e)}"
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction error: {str(e)}"
        )


@app.post("/explain", response_model=ExplainResponse, tags=["Explainability"])
def explain(patient: PatientInput):
    """
    Return SHAP-based explanation for why the model made its prediction.

    Returns:
    - base_value: average model prediction across training data
    - prediction_prob: actual predicted probability for this patient
    - top_features: ranked list of features driving the prediction
    """
    try:
        patient_dict = patient.model_dump()
        explanation = explain_single(patient_dict)

        return ExplainResponse(
            base_value=explanation["base_value"],
            prediction_prob=explanation["prediction_prob"],
            top_features=explanation["top_features"],
            message=(
                f"Top feature driving prediction: "
                f"{explanation['top_features'][0]['feature']} "
                f"({explanation['top_features'][0]['direction']})"
            ),
        )

    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Explanation error: {str(e)}"
        )


# ─── Run directly (for development) ──────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=True)
