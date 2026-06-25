"""
model/train.py
--------------
Trains an XGBoost binary classifier to predict 30-day hospital readmission.
Outputs:
  - model/artifacts/xgb_model.pkl  (trained model)
  - model/artifacts/le_*.pkl       (label encoders)
  - model/artifacts/scaler.pkl     (feature scaler)
  - Metrics printed to stdout
  - Fairness analysis printed to stdout
"""

import os
import sys
import warnings
warnings.filterwarnings("ignore")

# Make sure utils/ is importable when running this script directly
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import joblib
import xgboost as xgb

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, classification_report,
    confusion_matrix,
)

from utils.preprocessing import (
    load_raw_dataset, engineer_features, clean_data,
    encode_categoricals, scale_features,
    FEATURE_COLS, TARGET_COL, ARTIFACTS_DIR,
)

# ─── Paths ────────────────────────────────────────────────────────────────────
MODEL_PATH = os.path.join(ARTIFACTS_DIR, "xgb_model.pkl")


def print_section(title: str):
    print("\n" + "=" * 60)
    print(f"  {title}")
    print("=" * 60)


def evaluate_model(model, X_test, y_test):
    """Print standard classification metrics."""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    print_section("MODEL EVALUATION")
    print(f"  Accuracy  : {accuracy_score(y_test, y_pred):.4f}")
    print(f"  Precision : {precision_score(y_test, y_pred, zero_division=0):.4f}")
    print(f"  Recall    : {recall_score(y_test, y_pred, zero_division=0):.4f}")
    print(f"  F1 Score  : {f1_score(y_test, y_pred, zero_division=0):.4f}")
    print(f"  ROC-AUC   : {roc_auc_score(y_test, y_prob):.4f}")
    print("\n  Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["No Readmit", "Readmit <30d"], zero_division=0))

    cm = confusion_matrix(y_test, y_pred)
    print("  Confusion Matrix:")
    print(f"    TN={cm[0,0]:5d}  FP={cm[0,1]:5d}")
    print(f"    FN={cm[1,0]:5d}  TP={cm[1,1]:5d}")


def fairness_analysis(model, X_test, y_test, df_test_raw):
    """
    Simple bias detection:
    Compare model performance across gender and age groups.
    Flags groups with >10pp accuracy gap vs. overall accuracy.
    """
    print_section("FAIRNESS / BIAS ANALYSIS")

    y_pred = model.predict(X_test)
    overall_acc = accuracy_score(y_test, y_pred)
    print(f"  Overall Accuracy: {overall_acc:.4f}")

    y_test_arr = y_test.reset_index(drop=True)
    y_pred_arr = pd.Series(y_pred).reset_index(drop=True)
    df_demo = df_test_raw.reset_index(drop=True)

    # ── Gender fairness ───────────────────────────────────────────────────────
    if "gender" in df_demo.columns:
        print("\n  [Gender Groups]")
        for gender_val in df_demo["gender"].unique():
            mask = (df_demo["gender"] == gender_val).values
            if mask.sum() < 20:
                continue
            g_acc = accuracy_score(y_test_arr[mask], y_pred_arr[mask])
            g_recall = recall_score(y_test_arr[mask], y_pred_arr[mask], zero_division=0)
            flag = " ⚠️  BIAS ALERT" if abs(g_acc - overall_acc) > 0.10 else ""
            print(f"    {str(gender_val):<15} | n={int(mask.sum()):5d} | "
                  f"Acc={g_acc:.3f} | Recall={g_recall:.3f}{flag}")

    # ── Age fairness ──────────────────────────────────────────────────────────
    if "age" in df_demo.columns:
        print("\n  [Age Groups]")
        for age_val in sorted(df_demo["age"].unique()):
            mask = (df_demo["age"] == age_val).values
            if mask.sum() < 20:
                continue
            g_acc = accuracy_score(y_test_arr[mask], y_pred_arr[mask])
            g_recall = recall_score(y_test_arr[mask], y_pred_arr[mask], zero_division=0)
            flag = " ⚠️  BIAS ALERT" if abs(g_acc - overall_acc) > 0.10 else ""
            print(f"    {str(age_val):<15} | n={int(mask.sum()):5d} | "
                  f"Acc={g_acc:.3f} | Recall={g_recall:.3f}{flag}")

    print("\n  NOTE: Fairness thresholds here are illustrative (>10pp gap).")
    print("  Production systems should use formal metrics (e.g., equalized odds).")


def train():
    """Main training function."""

    # ── 1. Load & preprocess ──────────────────────────────────────────────────
    print_section("LOADING DATASET")
    df_raw = load_raw_dataset()
    print(f"  Raw shape: {df_raw.shape}")

    # We need the raw gender/age columns for fairness analysis later,
    # so preserve them before encoding
    df_engineered = engineer_features(df_raw)
    df_clean = clean_data(df_engineered)

    # Save raw demographic info aligned with cleaned index
    demo_cols = ["gender", "age"]
    df_demo = df_clean[[c for c in demo_cols if c in df_clean.columns]].copy()

    df_encoded = encode_categoricals(df_clean, fit=True)

    feature_cols = [c for c in FEATURE_COLS if c in df_encoded.columns]
    X = df_encoded[feature_cols].copy()
    y = df_encoded[TARGET_COL].copy()

    X = scale_features(X, fit=True)

    print(f"  Features  : {X.shape[1]}")
    print(f"  Samples   : {X.shape[0]}")
    print(f"  Target distribution:")
    print(f"    Readmitted (<30d): {int(y.sum())} ({y.mean()*100:.1f}%)")
    print(f"    Not readmitted   : {int((y == 0).sum())}")

    # ── 2. Train / test split ─────────────────────────────────────────────────
    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X, y, X.index, test_size=0.20, random_state=42, stratify=y
    )
    df_demo_test = df_demo.loc[idx_test]

    print_section("TRAINING XGBoost MODEL")

    # Class imbalance: use scale_pos_weight = negatives / positives
    neg, pos = (y_train == 0).sum(), (y_train == 1).sum()
    scale_pos_weight = neg / max(pos, 1)
    print(f"  scale_pos_weight = {scale_pos_weight:.2f}  (handles class imbalance)")

    model = xgb.XGBClassifier(
        n_estimators=400,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
        early_stopping_rounds=30,
        verbosity=0,
    )

    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=False,
    )

    best_iter = model.best_iteration if model.best_iteration is not None else model.n_estimators
    print(f"  Best iteration    : {best_iter}")

    # ── 3. Cross-validation AUC ───────────────────────────────────────────────
    cv_model = xgb.XGBClassifier(
        n_estimators=max(best_iter, 10),
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
        verbosity=0,
    )
    try:
        cv_scores = cross_val_score(
            cv_model, X, y, cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
            scoring="roc_auc", n_jobs=-1,
        )
        print(f"  5-fold CV ROC-AUC : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
    except Exception as e:
        print(f"  [WARN] Cross-validation skipped: {e}")

    # ── 4. Evaluation ─────────────────────────────────────────────────────────
    evaluate_model(model, X_test, y_test)

    # ── 5. Fairness ───────────────────────────────────────────────────────────
    fairness_analysis(model, X_test, y_test, df_demo_test)

    # ── 6. Save model ─────────────────────────────────────────────────────────
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    # Also save feature column order — critical for consistent inference
    joblib.dump(feature_cols, os.path.join(ARTIFACTS_DIR, "feature_cols.pkl"))
    # Save a small background sample of preprocessed training features —
    # required by SHAP's TreeExplainer when using model_output="probability"
    # (interventional feature_perturbation needs reference data)
    bg_sample = X_train.sample(min(100, len(X_train)), random_state=42)
    joblib.dump(bg_sample, os.path.join(ARTIFACTS_DIR, "background_sample.pkl"))

    print_section("ARTIFACTS SAVED")
    print(f"  Model    → {MODEL_PATH}")
    print(f"  Encoders → {ARTIFACTS_DIR}/le_*.pkl")
    print(f"  Scaler   → {ARTIFACTS_DIR}/scaler.pkl")
    print("\n  Training complete! ✓")


if __name__ == "__main__":
    train()
