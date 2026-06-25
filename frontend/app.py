"""
frontend/app.py
---------------
Streamlit-based Clinical Decision Support System UI.

Features:
  - Patient data input form
  - Real-time readmission risk prediction
  - SHAP waterfall visualization
  - High-risk alert banner
  - Feature importance display
"""

import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import streamlit as st
import pandas as pd
import numpy as np
import requests
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ─── Page config (must be first Streamlit call) ───────────────────────────────
st.set_page_config(
    page_title="CDSS — Readmission Risk",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── API base URL (FastAPI backend) ──────────────────────────────────────────
def _resolve_api_url() -> str:
    """
    Determine the FastAPI backend URL, checking sources in this order:
      1. Streamlit Cloud secrets (st.secrets["API_URL"]) — set this in
         your deployed app's "Secrets" settings on share.streamlit.io
      2. API_URL environment variable — used for local dev / Docker
      3. http://localhost:8000 — sensible local default
    """
    try:
        if "API_URL" in st.secrets:
            return st.secrets["API_URL"]
    except Exception:
        pass  # st.secrets raises if no secrets.toml exists locally — that's fine
    return os.getenv("API_URL", "http://localhost:8000")


API_URL = _resolve_api_url()

# ─── Custom CSS ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
  .cdss-header {
    background: linear-gradient(135deg, #1a3a5c 0%, #0d6efd 100%);
    color: white;
    padding: 24px 32px;
    border-radius: 12px;
    margin-bottom: 24px;
  }
  .cdss-header h1 { margin: 0; font-size: 2rem; }
  .cdss-header p  { margin: 6px 0 0 0; opacity: 0.85; }

  .risk-high {
    background: #fff0f0; border-left: 6px solid #dc3545;
    padding: 20px; border-radius: 8px; margin: 12px 0;
  }
  .risk-low {
    background: #f0fff4; border-left: 6px solid #198754;
    padding: 20px; border-radius: 8px; margin: 12px 0;
  }
  .risk-title { font-size: 1.4rem; font-weight: 700; margin: 0; }
  .risk-prob  { font-size: 2.2rem; font-weight: 800; margin: 4px 0; }

  .section-header {
    font-size: 1.1rem; font-weight: 700;
    color: #1a3a5c; border-bottom: 2px solid #0d6efd;
    padding-bottom: 6px; margin: 20px 0 12px 0;
  }

  .info-box {
    background: #f8f9fa; border: 1px solid #dee2e6;
    border-radius: 8px; padding: 14px; margin: 8px 0;
  }
</style>
""", unsafe_allow_html=True)


# ─── Header ──────────────────────────────────────────────────────────────────
st.markdown("""
<div class="cdss-header">
  <h1>🏥 Clinical Decision Support System</h1>
  <p>XGBoost + SHAP | 30-Day Hospital Readmission Risk Prediction | UCI Diabetes Dataset</p>
</div>
""", unsafe_allow_html=True)


# ─── Sidebar: patient input form ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 👤 Patient Information")
    st.markdown("Fill in patient details and click **Predict** to assess readmission risk.")

    with st.expander("📋 Demographics", expanded=True):
        race = st.selectbox(
            "Race",
            ["Caucasian", "AfricanAmerican", "Hispanic", "Asian", "Other"],
            index=0,
        )
        gender = st.selectbox("Gender", ["Female", "Male"], index=0)
        age = st.selectbox(
            "Age Bracket",
            ["[0-10)", "[10-20)", "[20-30)", "[30-40)", "[40-50)",
             "[50-60)", "[60-70)", "[70-80)", "[80-90)", "[90-100)"],
            index=6,
        )

    with st.expander("🏨 Admission Details", expanded=True):
        admission_type_id = st.slider(
            "Admission Type (1=Emergency, 2=Urgent, 3=Elective)", 1, 8, 1
        )
        discharge_disposition_id = st.slider(
            "Discharge Disposition (1=Home, 3=SNF, 11=Expired)", 1, 29, 1
        )
        admission_source_id = st.slider(
            "Admission Source (7=Emergency Room, 1=Referral)", 1, 25, 7
        )
        time_in_hospital = st.slider(
            "Days in Hospital", 1, 14, 5
        )

    with st.expander("💊 Procedures & Medications", expanded=True):
        num_lab_procedures = st.slider("# Lab Procedures", 0, 132, 44)
        num_procedures     = st.slider("# Procedures", 0, 6, 1)
        num_medications    = st.slider("# Medications", 1, 81, 15)
        number_diagnoses   = st.slider("# Diagnoses", 1, 16, 7)

    with st.expander("📈 Prior Utilization", expanded=False):
        number_outpatient = st.slider("Prior Outpatient Visits", 0, 42, 0)
        number_emergency  = st.slider("Prior Emergency Visits", 0, 76, 0)
        number_inpatient  = st.slider("Prior Inpatient Visits", 0, 21, 0)

    with st.expander("🔬 Lab Results", expanded=False):
        max_glu_serum = st.selectbox(
            "Max Glucose Serum", ["None", "Norm", ">200", ">300"]
        )
        a1c_result = st.selectbox(
            "HbA1c Result", ["None", "Norm", ">7", ">8"]
        )

    with st.expander("💉 Medications", expanded=False):
        metformin    = st.selectbox("Metformin",      ["No", "Steady", "Up", "Down"])
        insulin      = st.selectbox("Insulin",         ["No", "Steady", "Up", "Down"])
        change       = st.selectbox("Medication Change", ["No", "Ch"])
        diabetes_med = st.selectbox("On Diabetes Medication", ["Yes", "No"])

    st.markdown("---")
    predict_btn = st.button("🔍 Predict Readmission Risk", type="primary", use_container_width=True)
    st.caption(
        "ℹ️ First request may take up to a minute if the backend is "
        "waking up from a free-tier sleep — this is normal, just wait."
    )


# ─── Build patient dict ───────────────────────────────────────────────────────
patient_data = {
    "race": race,
    "gender": gender,
    "age": age,
    "admission_type_id": admission_type_id,
    "discharge_disposition_id": discharge_disposition_id,
    "admission_source_id": admission_source_id,
    "time_in_hospital": time_in_hospital,
    "num_lab_procedures": num_lab_procedures,
    "num_procedures": num_procedures,
    "num_medications": num_medications,
    "number_outpatient": number_outpatient,
    "number_emergency": number_emergency,
    "number_inpatient": number_inpatient,
    "number_diagnoses": number_diagnoses,
    "max_glu_serum": max_glu_serum,
    "A1Cresult": a1c_result,
    "metformin": metformin,
    "insulin": insulin,
    "change": change,
    "diabetesMed": diabetes_med,
}


# ─── Helper: call API (with cold-start-aware retry) ──────────────────────────
# Render's free tier spins down the API after 15 min idle, and the very first
# request after a deploy may also trigger model training. Both can take up to
# ~60-90 seconds, so we retry with generous timeouts instead of failing fast.
def _post_with_retry(endpoint: str, data: dict, timeout: int, retries: int = 2):
    last_err = None
    for attempt in range(retries + 1):
        try:
            r = requests.post(f"{API_URL}{endpoint}", json=data, timeout=timeout)
            r.raise_for_status()
            return r.json(), None
        except requests.exceptions.ConnectionError:
            last_err = "Cannot reach API. Is the backend running?"
        except requests.exceptions.Timeout:
            last_err = (
                "API is waking up from sleep (free-tier cold start) or training "
                "the model for the first time — this can take up to a minute. Retrying..."
            )
        except Exception as e:
            last_err = str(e)
            break  # non-network errors (e.g. 422 validation) won't fix themselves
        if attempt < retries:
            import time
            time.sleep(5)
    return None, last_err


def call_predict(data: dict):
    return _post_with_retry("/predict", data, timeout=60)


def call_explain(data: dict):
    return _post_with_retry("/explain", data, timeout=90)


# ─── Render SHAP waterfall ────────────────────────────────────────────────────
def render_shap_chart(top_features: list, base_value: float, pred_prob: float):
    features  = [f["feature"] for f in top_features]
    shap_vals = [f["shap_value"] for f in top_features]
    colors    = ["#dc3545" if v > 0 else "#198754" for v in shap_vals]

    fig, ax = plt.subplots(figsize=(9, 5))
    fig.patch.set_facecolor("#f8f9fa")
    ax.set_facecolor("#f8f9fa")

    bars = ax.barh(
        [f[:32] for f in features[::-1]],
        shap_vals[::-1],
        color=colors[::-1],
        alpha=0.85,
        edgecolor="white",
        linewidth=0.5,
    )
    ax.axvline(0, color="#333", linewidth=1)

    for bar, val in zip(bars, shap_vals[::-1]):
        offset = 0.0008 if val >= 0 else -0.0008
        ha = "left" if val >= 0 else "right"
        ax.text(
            bar.get_width() + offset,
            bar.get_y() + bar.get_height() / 2,
            f"{val:+.4f}",
            va="center", ha=ha, fontsize=8.5,
        )

    ax.set_xlabel("SHAP contribution to readmission probability", fontsize=10)
    ax.set_title(
        f"Why this prediction?   Base={base_value:.3f} → Predicted={pred_prob:.3f}",
        fontsize=11, fontweight="bold", pad=10,
    )
    ax.spines[["top", "right"]].set_visible(False)

    red_patch   = mpatches.Patch(color="#dc3545", alpha=0.85, label="↑ Increases risk")
    green_patch = mpatches.Patch(color="#198754", alpha=0.85, label="↓ Decreases risk")
    ax.legend(handles=[red_patch, green_patch], fontsize=9, loc="lower right")

    plt.tight_layout()
    return fig


# ─── Main panel ──────────────────────────────────────────────────────────────
col_left, col_right = st.columns([1.1, 1], gap="large")

with col_left:
    st.markdown('<div class="section-header">🩺 Patient Summary</div>', unsafe_allow_html=True)

    summary_df = pd.DataFrame({
        "Field": list(patient_data.keys()),
        "Value": [str(v) for v in patient_data.values()],
    })
    st.dataframe(summary_df, use_container_width=True, hide_index=True, height=420)

with col_right:
    st.markdown('<div class="section-header">📊 Prediction Result</div>', unsafe_allow_html=True)

    if not predict_btn:
        st.info("👈 Fill in patient details in the sidebar and click **Predict Readmission Risk**.")

        st.markdown('<div class="section-header">ℹ️ About This System</div>', unsafe_allow_html=True)
        st.markdown("""
        <div class="info-box">
        <b>Dataset:</b> UCI Diabetes 130-US Hospitals (1999–2008)<br>
        <b>Model:</b> XGBoost binary classifier<br>
        <b>Target:</b> 30-day hospital readmission<br>
        <b>Explainability:</b> SHAP TreeExplainer<br><br>
        <i>⚠️ For clinical decision support only. Not a substitute for physician judgment.</i>
        </div>
        """, unsafe_allow_html=True)

    else:
        with st.spinner("Contacting API — predicting..."):
            pred_result, err = call_predict(patient_data)

        if err:
            st.error(f"❌ {err}")
        else:
            prob    = pred_result["probability"]
            is_high = pred_result["prediction"] == 1

            card_class = "risk-high" if is_high else "risk-low"
            emoji      = "🔴" if is_high else "🟢"

            st.markdown(f"""
            <div class="{card_class}">
              <div class="risk-title">{emoji} {pred_result['risk_label']}</div>
              <div class="risk-prob">{prob*100:.1f}%</div>
              <div>Readmission probability within 30 days</div>
            </div>
            """, unsafe_allow_html=True)

            if is_high:
                st.warning(
                    "⚠️ **Clinical Alert:** This patient is at elevated risk of readmission. "
                    "Consider enhanced discharge planning, medication reconciliation, "
                    "and scheduling a follow-up within 7 days."
                )

            st.progress(prob, text=f"Risk Score: {prob*100:.1f}%")

            st.markdown(f"**Advisory:** {pred_result['message']}")

            st.markdown("---")

            st.markdown('<div class="section-header">🔎 Prediction Explanation (SHAP)</div>',
                        unsafe_allow_html=True)

            with st.spinner("Computing SHAP explanation..."):
                expl_result, expl_err = call_explain(patient_data)

            if expl_err:
                st.error(f"Explanation error: {expl_err}")
            else:
                fig = render_shap_chart(
                    expl_result["top_features"],
                    expl_result["base_value"],
                    expl_result["prediction_prob"],
                )
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)

                st.markdown("**Top Contributing Features:**")
                top_df = pd.DataFrame(expl_result["top_features"])
                top_df = top_df[["feature", "shap_value", "direction"]].rename(columns={
                    "feature": "Feature",
                    "shap_value": "SHAP Value",
                    "direction": "Impact",
                })
                st.dataframe(top_df, use_container_width=True, hide_index=True, height=320)


# ─── Footer ───────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<center style='color:#888; font-size:0.85rem;'>"
    "CDSS v1.0 | XGBoost + SHAP | UCI Diabetes Dataset | "
    "⚕️ For clinical decision support only — not a substitute for physician judgment"
    "</center>",
    unsafe_allow_html=True,
)
