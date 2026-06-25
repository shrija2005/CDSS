"""
model/explain.py
----------------
SHAP-based explainability for both global (dataset-level) and local
(individual prediction) explanations.

Two public functions:
  - global_feature_importance(X_sample)  -> dict + saves a plot PNG
  - explain_single(patient_dict)         -> dict of feature contributions

NOTE on SHAP/XGBoost compatibility:
Some xgboost + shap version combinations raise
"Categorical split is not yet supported" when using
TreeExplainer(model_output="probability") (interventional perturbation),
even when no feature is actually marked categorical. The safe, version-
robust approach is feature_perturbation="tree_path_dependent" with
model_output="raw" (log-odds / margin space), then converting to a
probability ourselves with the sigmoid function. This avoids the
incompatibility entirely and works with any tree-based model.
"""

import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import shap
import joblib
import matplotlib
matplotlib.use("Agg")   # headless mode (no display required)
import matplotlib.pyplot as plt

from model.predict import get_model_and_features
from utils.preprocessing import (
    engineer_features, clean_data, encode_categoricals,
    scale_features, ARTIFACTS_DIR,
)

# Where to save plot images
PLOTS_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "plots")


def _sigmoid(x):
    """Convert raw XGBoost margin/log-odds output to a probability."""
    return 1.0 / (1.0 + np.exp(-x))


def _preprocess_for_explain(patient_dict_or_df):
    """Shared preprocessing before SHAP explanation."""
    model, feature_cols = get_model_and_features()

    if isinstance(patient_dict_or_df, dict):
        df = pd.DataFrame([patient_dict_or_df])
    else:
        df = patient_dict_or_df.copy()

    df = engineer_features(df)
    df = clean_data(df)
    df = encode_categoricals(df, fit=False)
    df = scale_features(df, fit=False)

    for col in feature_cols:
        if col not in df.columns:
            df[col] = 0

    return df[feature_cols], model, feature_cols


def get_shap_explainer(model):
    """
    Create a SHAP TreeExplainer for XGBoost using tree_path_dependent
    perturbation (does not require background data, and is immune to the
    categorical-split compatibility error some shap/xgboost combos raise).
    Output is in raw margin (log-odds) space; convert with _sigmoid().
    """
    explainer = shap.TreeExplainer(
        model, feature_perturbation="tree_path_dependent", model_output="raw"
    )
    return explainer


def explain_single(patient_dict: dict) -> dict:
    """
    Compute SHAP values for a single patient prediction.

    Returns
    -------
    dict with:
        base_value      : float  (model's average prediction, as a probability)
        prediction_prob : float  (actual model output, as a probability)
        top_features    : list of dicts with {feature, raw_value, shap_value, direction}
        shap_values_all : dict   {feature: shap_value}  (all features, margin space)
    """
    X_instance, model, feature_cols = _preprocess_for_explain(patient_dict)

    explainer = get_shap_explainer(model)
    shap_values = explainer.shap_values(X_instance)

    # shap_values may be 2D [1 x n_features] for binary classifiers,
    # or a list [class0_array, class1_array] depending on SHAP version
    if isinstance(shap_values, list):
        sv = np.array(shap_values[1])[0]   # class=1
    else:
        sv = np.array(shap_values)[0]

    base_margin = explainer.expected_value
    if isinstance(base_margin, (list, np.ndarray)):
        base_margin = float(np.array(base_margin).flatten()[-1])
    else:
        base_margin = float(base_margin)

    # Raw margin -> probability space for human-readable output
    base_value_prob = _sigmoid(base_margin)
    prediction_margin = base_margin + float(sv.sum())
    prediction_prob = _sigmoid(prediction_margin)

    # Build sorted feature contribution dict (kept in margin/log-odds units,
    # which is what SHAP additivity guarantees: base_margin + sum(sv) = prediction_margin)
    feature_values = X_instance.iloc[0].to_dict()
    contributions = [
        {
            "feature": feat,
            "raw_value": round(float(feature_values[feat]), 4),
            "shap_value": round(float(sv[i]), 4),
            "direction": "↑ increases risk" if sv[i] > 0 else "↓ decreases risk",
        }
        for i, feat in enumerate(feature_cols)
    ]
    contributions_sorted = sorted(
        contributions, key=lambda x: abs(x["shap_value"]), reverse=True
    )

    return {
        "base_value": round(base_value_prob, 4),
        "prediction_prob": round(prediction_prob, 4),
        "top_features": contributions_sorted[:10],   # top 10 for UI
        "shap_values_all": {
            c["feature"]: c["shap_value"] for c in contributions
        },
    }


def global_feature_importance(X_sample: pd.DataFrame, save_plot: bool = True) -> dict:
    """
    Compute global feature importance using mean |SHAP| across a sample.

    Parameters
    ----------
    X_sample : Pre-processed feature DataFrame (already encoded/scaled)
    save_plot : If True, saves a bar chart PNG to data/plots/

    Returns
    -------
    dict {feature: mean_abs_shap_value}  sorted descending
    """
    model, feature_cols = get_model_and_features()
    explainer = get_shap_explainer(model)
    shap_values = explainer.shap_values(X_sample)

    if isinstance(shap_values, list):
        sv_matrix = np.array(shap_values[1])
    else:
        sv_matrix = np.array(shap_values)

    mean_abs = np.abs(sv_matrix).mean(axis=0)
    importance = dict(zip(feature_cols, mean_abs.tolist()))
    importance = dict(sorted(importance.items(), key=lambda x: x[1], reverse=True))

    if save_plot:
        os.makedirs(PLOTS_DIR, exist_ok=True)
        fig, ax = plt.subplots(figsize=(10, 7))

        features = list(importance.keys())[:15]
        values = [importance[f] for f in features]

        colors = ["#e74c3c" if v > np.median(values) else "#3498db" for v in values]
        bars = ax.barh(features[::-1], values[::-1], color=colors[::-1], alpha=0.85)

        ax.set_xlabel("Mean |SHAP Value| (log-odds impact on model output)", fontsize=12)
        ax.set_title("Global Feature Importance — SHAP", fontsize=14, fontweight="bold")
        ax.spines[["top", "right"]].set_visible(False)

        # Annotate bars
        for bar, val in zip(bars, values[::-1]):
            ax.text(
                bar.get_width() + 0.0005, bar.get_y() + bar.get_height() / 2,
                f"{val:.4f}", va="center", fontsize=9,
            )

        plt.tight_layout()
        plot_path = os.path.join(PLOTS_DIR, "global_shap_importance.png")
        plt.savefig(plot_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"[INFO] SHAP importance plot saved -> {plot_path}")

    return importance


def generate_shap_waterfall_plot(patient_dict: dict, save_path: str = None) -> str:
    """
    Generate a SHAP waterfall plot for a single patient.
    Returns the path to the saved PNG.
    """
    explanation = explain_single(patient_dict)
    top = explanation["top_features"]

    features = [t["feature"] for t in top]
    shap_vals = [t["shap_value"] for t in top]
    base = explanation["base_value"]

    os.makedirs(PLOTS_DIR, exist_ok=True)
    if save_path is None:
        save_path = os.path.join(PLOTS_DIR, "waterfall_single.png")

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ["#e74c3c" if v > 0 else "#2ecc71" for v in shap_vals]
    y_pos = range(len(features))

    ax.barh(list(y_pos), shap_vals, color=colors, alpha=0.85)
    ax.set_yticks(list(y_pos))
    ax.set_yticklabels([f[:30] for f in features], fontsize=10)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("SHAP value (log-odds contribution to readmission risk)", fontsize=11)
    ax.set_title(
        f"Individual Prediction Explanation\n"
        f"Base probability: {base:.3f} -> Predicted: {explanation['prediction_prob']:.3f}",
        fontsize=12, fontweight="bold",
    )
    ax.spines[["top", "right"]].set_visible(False)

    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="#e74c3c", alpha=0.85, label="increases risk"),
        Patch(facecolor="#2ecc71", alpha=0.85, label="decreases risk"),
    ]
    ax.legend(handles=legend_elements, loc="lower right", fontsize=9)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()

    return save_path
