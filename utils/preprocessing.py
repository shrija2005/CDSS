"""
utils/preprocessing.py
-----------------------
Shared preprocessing logic used by both training and prediction pipelines.
This ensures consistent feature engineering across train/test/API calls.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib
import os

# ─── Column definitions ────────────────────────────────────────────────────────
# These are the features used in the final model (after engineering).
FEATURE_COLS = [
    "race", "gender", "age", "admission_type_id", "discharge_disposition_id",
    "admission_source_id", "time_in_hospital", "num_lab_procedures",
    "num_procedures", "num_medications", "number_outpatient", "number_emergency",
    "number_inpatient", "number_diagnoses", "max_glu_serum", "A1Cresult",
    "metformin", "insulin", "change", "diabetesMed",
    "num_med_changes",        # engineered
    "service_utilization",    # engineered
]

TARGET_COL = "readmitted_binary"   # 1 = readmitted <30 days, 0 = not

# Columns to label-encode
CATEGORICAL_COLS = [
    "race", "gender", "age", "max_glu_serum", "A1Cresult",
    "metformin", "insulin", "change", "diabetesMed",
]

# Artifact paths (models, encoders, scaler saved here)
ARTIFACTS_DIR = os.path.join(os.path.dirname(__file__), "..", "model", "artifacts")


def load_raw_dataset() -> pd.DataFrame:
    """
    Load the Diabetes 130-US Hospitals dataset directly from UCI.
    No manual download needed — pandas reads the CSV over HTTP.
    Falls back to a local copy in data/ if network is unavailable,
    and to a small synthetic sample as a last resort so the pipeline
    always runs end-to-end.
    """
    url = (
        "https://archive.ics.uci.edu/ml/machine-learning-databases/"
        "00296/dataset_diabetes.zip"
    )
    local_path = os.path.join(os.path.dirname(__file__), "..", "data", "diabetic_data.csv")

    if os.path.exists(local_path):
        print("[INFO] Loading from local cache:", local_path)
        df = pd.read_csv(local_path, na_values=["?"])
        return df

    print("[INFO] Downloading dataset from UCI...")
    try:
        df = pd.read_csv(url, compression="zip", na_values=["?"])
        if df.shape[1] < 5:
            raise ValueError("Unexpected format from primary URL")
    except Exception as e1:
        print(f"[WARN] Primary URL failed ({e1}); trying fallback mirror...")
        try:
            fallback = (
                "https://raw.githubusercontent.com/dssg/uci-diabetes/"
                "master/diabetic_data.csv"
            )
            df = pd.read_csv(fallback, na_values=["?"])
        except Exception as e2:
            print(f"[WARN] Fallback also failed ({e2}); generating synthetic sample dataset "
                  "so the pipeline can still run offline.")
            df = _generate_synthetic_fallback()

    os.makedirs(os.path.dirname(local_path), exist_ok=True)
    df.to_csv(local_path, index=False)
    print("[INFO] Dataset cached to:", local_path)

    return df


def _generate_synthetic_fallback(n=5000, seed=42) -> pd.DataFrame:
    """
    Generates a synthetic dataset that mimics the schema of the UCI Diabetes
    130-US Hospitals dataset. Used ONLY if network access to UCI is unavailable,
    so the full pipeline (train/predict/explain/API/UI) remains runnable.
    """
    rng = np.random.RandomState(seed)

    races = ["Caucasian", "AfricanAmerican", "Hispanic", "Asian", "Other"]
    genders = ["Female", "Male"]
    ages = ["[0-10)", "[10-20)", "[20-30)", "[30-40)", "[40-50)",
            "[50-60)", "[60-70)", "[70-80)", "[80-90)", "[90-100)"]
    med_options = ["No", "Steady", "Up", "Down"]
    glu_options = ["None", "Norm", ">200", ">300"]
    a1c_options = ["None", "Norm", ">7", ">8"]

    df = pd.DataFrame({
        "encounter_id": np.arange(n),
        "patient_nbr": np.arange(n) + 100000,
        "race": rng.choice(races, n, p=[0.5, 0.2, 0.1, 0.1, 0.1]),
        "gender": rng.choice(genders, n),
        "age": rng.choice(ages, n),
        "weight": [np.nan] * n,
        "admission_type_id": rng.randint(1, 9, n),
        "discharge_disposition_id": rng.randint(1, 30, n),
        "admission_source_id": rng.randint(1, 26, n),
        "time_in_hospital": rng.randint(1, 15, n),
        "payer_code": [np.nan] * n,
        "medical_specialty": [np.nan] * n,
        "num_lab_procedures": rng.randint(1, 100, n),
        "num_procedures": rng.randint(0, 6, n),
        "num_medications": rng.randint(1, 50, n),
        "number_outpatient": rng.poisson(0.3, n),
        "number_emergency": rng.poisson(0.2, n),
        "number_inpatient": rng.poisson(0.4, n),
        "diag_1": rng.randint(1, 999, n).astype(str),
        "diag_2": rng.randint(1, 999, n).astype(str),
        "diag_3": rng.randint(1, 999, n).astype(str),
        "number_diagnoses": rng.randint(1, 16, n),
        "max_glu_serum": rng.choice(glu_options, n, p=[0.7, 0.15, 0.1, 0.05]),
        "A1Cresult": rng.choice(a1c_options, n, p=[0.6, 0.15, 0.15, 0.1]),
        "metformin": rng.choice(med_options, n, p=[0.7, 0.2, 0.05, 0.05]),
        "insulin": rng.choice(med_options, n, p=[0.5, 0.3, 0.1, 0.1]),
        "change": rng.choice(["No", "Ch"], n, p=[0.6, 0.4]),
        "diabetesMed": rng.choice(["Yes", "No"], n, p=[0.8, 0.2]),
    })

    # Many other med columns the real dataset has — fill with "No" so
    # engineer_features() can compute num_med_changes consistently.
    extra_meds = [
        "repaglinide", "nateglinide", "chlorpropamide", "glimepiride",
        "acetohexamide", "glipizide", "glyburide", "tolbutamide",
        "pioglitazone", "rosiglitazone", "acarbose", "miglitol",
        "troglitazone", "tolazamide", "examide", "citoglipton",
        "glyburide-metformin", "glipizide-metformin",
        "glimepiride-pioglitazone", "metformin-rosiglitazone",
        "metformin-pioglitazone",
    ]
    for col in extra_meds:
        df[col] = "No"

    # Simulate a plausible readmission target correlated with risk factors
    risk_score = (
        0.15 * (df["number_inpatient"] > 1).astype(int)
        + 0.10 * (df["number_emergency"] > 0).astype(int)
        + 0.10 * (df["time_in_hospital"] > 7).astype(int)
        + 0.10 * (df["insulin"] == "Up").astype(int)
        + 0.05 * (df["A1Cresult"] == ">8").astype(int)
        + rng.uniform(0, 0.3, n)
    )
    df["readmitted"] = np.where(
        risk_score > np.quantile(risk_score, 0.80), "<30",
        np.where(risk_score > np.quantile(risk_score, 0.50), ">30", "NO")
    )

    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Feature engineering steps applied to raw dataframe.
    Creates derived features that improve model performance.
    """
    df = df.copy()

    # ── Target: readmitted within 30 days = 1, else 0 ───────────────────────
    if "readmitted" in df.columns:
        df[TARGET_COL] = (df["readmitted"] == "<30").astype(int)

    # ── Derived features ─────────────────────────────────────────────────────
    # Number of medication changes (proxy for health deterioration)
    med_cols = [
        "metformin", "repaglinide", "nateglinide", "chlorpropamide",
        "glimepiride", "acetohexamide", "glipizide", "glyburide", "tolbutamide",
        "pioglitazone", "rosiglitazone", "acarbose", "miglitol", "troglitazone",
        "tolazamide", "examide", "citoglipton", "insulin",
        "glyburide-metformin", "glipizide-metformin",
        "glimepiride-pioglitazone", "metformin-rosiglitazone",
        "metformin-pioglitazone",
    ]
    available_med_cols = [c for c in med_cols if c in df.columns]
    if available_med_cols:
        df["num_med_changes"] = (
            df[available_med_cols]
            .isin(["Up", "Down"])
            .sum(axis=1)
        )
    else:
        df["num_med_changes"] = 0

    # Total service utilization (outpatient + emergency + inpatient visits)
    for c in ["number_outpatient", "number_emergency", "number_inpatient"]:
        if c not in df.columns:
            df[c] = 0
    df["service_utilization"] = (
        df["number_outpatient"] + df["number_emergency"] + df["number_inpatient"]
    )

    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Handle missing values, drop irrelevant columns, and clean inconsistencies.
    """
    df = df.copy()

    # Drop columns with excessive missingness or that are identifiers
    drop_cols = [
        "encounter_id", "patient_nbr",
        "weight",          # >95% missing
        "payer_code",      # not clinically relevant
        "medical_specialty",  # >50% missing
        "diag_1", "diag_2", "diag_3",  # raw ICD codes — not encoded here
        "readmitted",       # replaced by readmitted_binary
    ]
    df.drop(columns=[c for c in drop_cols if c in df.columns], inplace=True)

    # Fill remaining categorical NaN with mode
    for col in CATEGORICAL_COLS:
        if col in df.columns and df[col].isna().any():
            mode_val = df[col].mode()
            if len(mode_val) > 0:
                df[col] = df[col].fillna(mode_val[0])

    # Fill numerical NaN with median
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    for col in num_cols:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())

    return df


def encode_categoricals(df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
    """
    Label-encode categorical columns.
    If fit=True, fit new encoders and save them.
    If fit=False, load saved encoders (for inference).
    """
    df = df.copy()
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)

    for col in CATEGORICAL_COLS:
        if col not in df.columns:
            continue
        encoder_path = os.path.join(ARTIFACTS_DIR, f"le_{col}.pkl")

        if fit:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            joblib.dump(le, encoder_path)
        else:
            le = joblib.load(encoder_path)
            # Handle unseen labels gracefully (map to first known class)
            known_classes = set(le.classes_)
            df[col] = df[col].astype(str).apply(
                lambda x: x if x in known_classes else le.classes_[0]
            )
            df[col] = le.transform(df[col])

    return df


def scale_features(X: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
    """
    StandardScaler for numerical features (improves XGBoost convergence slightly).
    Saves/loads scaler artifact.
    """
    scaler_path = os.path.join(ARTIFACTS_DIR, "scaler.pkl")
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)

    if fit:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        joblib.dump(scaler, scaler_path)
    else:
        scaler = joblib.load(scaler_path)
        X_scaled = scaler.transform(X)

    return pd.DataFrame(X_scaled, columns=X.columns, index=X.index)


def full_pipeline(df: pd.DataFrame, fit: bool = True):
    """
    End-to-end preprocessing:
      raw dataframe → (X, y) ready for model training or inference.

    Parameters
    ----------
    df   : Raw input dataframe
    fit  : True during training (fit+save encoders/scaler),
           False during inference (load saved artifacts)

    Returns
    -------
    X    : Feature matrix (DataFrame)
    y    : Target series (or None if target not present)
    """
    df = engineer_features(df)
    df = clean_data(df)
    df = encode_categoricals(df, fit=fit)

    # Select only model features that exist in this dataframe
    feature_cols = [c for c in FEATURE_COLS if c in df.columns]

    X = df[feature_cols].copy()
    y = df[TARGET_COL].copy() if TARGET_COL in df.columns else None

    X = scale_features(X, fit=fit)

    return X, y
