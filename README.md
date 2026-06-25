# 🏥 Clinical Decision Support System (CDSS)

> **30-Day Hospital Readmission Risk Prediction using XGBoost + SHAP**

A production-style, end-to-end ML system that predicts whether a diabetic patient
will be readmitted to hospital within 30 days of discharge — with full explainability,
fairness analysis, a REST API, and an interactive clinical UI.

---

## 📋 Features

| Feature | Details |
|---|---|
| **Dataset** | UCI Diabetes 130-US Hospitals (1999–2008, ~100k records) |
| **Model** | XGBoost binary classifier with class-imbalance handling |
| **Explainability** | SHAP TreeExplainer (global + per-patient) |
| **Fairness** | Bias detection across gender & age groups |
| **API** | FastAPI with Swagger UI at `/docs` |
| **UI** | Streamlit dashboard with SHAP waterfall chart |
| **Packaging** | Docker + docker-compose |

---

## 🗂 Project Structure

```
cdss-project/
├── data/
│   ├── diabetic_data.csv        # cached dataset (auto-downloaded on first run)
│   └── plots/                   # SHAP plot outputs
├── model/
│   ├── artifacts/                # saved model, encoders, scaler (created after training)
│   ├── __init__.py
│   ├── train.py                  # training pipeline
│   ├── predict.py                # inference functions
│   └── explain.py                # SHAP explanation functions
├── api/
│   └── main.py                   # FastAPI backend
├── frontend/
│   └── app.py                    # Streamlit UI
├── utils/
│   ├── __init__.py
│   └── preprocessing.py          # shared preprocessing logic
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── docker-entrypoint.sh
└── README.md
```

---

## 🚀 Quick Start

### Option A — Docker Compose (recommended)

```bash
cd cdss-project
docker-compose up --build
```

- **Streamlit UI** → http://localhost:8501
- **FastAPI Docs** → http://localhost:8000/docs

This runs three services in order: `cdss-trainer` (trains once) → `cdss-api` →
`cdss-frontend`, sharing model artifacts through a Docker volume.

---

### Option B — Single Docker container

```bash
docker build -t cdss .
docker run -p 8000:8000 -p 8501:8501 cdss
```

This uses `docker-entrypoint.sh`, which trains the model on first run, then
starts the API and UI together inside one container.

---

### Option C — Local Python (no Docker)

**1. Install dependencies**

```bash
pip install -r requirements.txt
```

**2. Train the model**
_(Downloads the UCI dataset automatically on first run — no manual download needed)_

```bash
python model/train.py
```

Expected output:
```
LOADING DATASET
  Raw shape: (101766, 50)
  Features  : 22
  ...
MODEL EVALUATION
  Accuracy  : 0.89
  ROC-AUC   : 0.78
  ...
FAIRNESS / BIAS ANALYSIS
  [Gender Groups]
    Female    | n=12234 | Acc=0.891 | Recall=0.612
    Male      | n=11988 | Acc=0.893 | Recall=0.598
ARTIFACTS SAVED
  Model → model/artifacts/xgb_model.pkl
```

> **Note:** If archive.ics.uci.edu is unreachable (e.g. corporate firewall, no
> internet), `utils/preprocessing.py` automatically falls back to a small
> synthetic dataset with the same schema, so the full pipeline (train → predict
> → explain → API → UI) still runs end-to-end. Real metrics will differ once you
> train on the real UCI data with normal internet access.

**3. Start the FastAPI backend**

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

**4. Start the Streamlit frontend** (new terminal)

```bash
streamlit run frontend/app.py
```

---

## 🔌 API Reference

### `POST /predict`

Predict readmission risk for a patient.

**Request body:**
```json
{
  "race": "Caucasian",
  "gender": "Female",
  "age": "[70-80)",
  "time_in_hospital": 7,
  "num_lab_procedures": 55,
  "number_inpatient": 3,
  "insulin": "Up",
  "A1Cresult": ">8",
  "diabetesMed": "Yes"
}
```

**Response:**
```json
{
  "prediction": 1,
  "probability": 0.9799,
  "risk_label": "HIGH RISK",
  "confidence": "98.0%",
  "message": "⚠️ HIGH RISK: Consider enhanced discharge planning..."
}
```

### `POST /explain`

Get a SHAP-based explanation for a prediction.

**Response:**
```json
{
  "base_value": 0.5652,
  "prediction_prob": 0.9799,
  "top_features": [
    {"feature": "number_inpatient", "shap_value": 2.5858, "direction": "↑ increases risk"},
    {"feature": "insulin", "shap_value": 0.7598, "direction": "↑ increases risk"}
  ],
  "message": "Top feature driving prediction: number_inpatient (↑ increases risk)"
}
```

### `GET /schema`

Returns an example patient payload you can use as a starting template.

### `GET /docs`

Interactive Swagger UI for exploring and testing the API live.

---

## 🧠 Model Details

- **Algorithm:** XGBoost (`XGBClassifier`)
- **Class imbalance:** handled via `scale_pos_weight` = negatives / positives
- **Early stopping:** 30 rounds, monitored on hold-out logloss
- **Validation:** 5-fold stratified cross-validation (ROC-AUC)
- **Hyperparameters:** `n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8`

**Typical metrics on the real UCI dataset (hold-out test set):**

| Metric | Score (approx.) |
|---|---|
| Accuracy | ~88–90% |
| Precision | ~45–55% |
| Recall | ~50–60% |
| F1 | ~50–58% |
| ROC-AUC | ~76–79% |

_(Readmission within 30 days is a hard, imbalanced problem — recall/precision
in this range is consistent with published benchmarks on this dataset.
Exact values vary slightly between runs due to random splits.)_

---

## 🔎 Explainability Notes

`model/explain.py` uses SHAP's `TreeExplainer` with
`feature_perturbation="tree_path_dependent"` and `model_output="raw"`, then
converts the raw margin (log-odds) output to a probability with the sigmoid
function. This is a deliberate, version-robust choice: some XGBoost + SHAP
version combinations raise a `"Categorical split is not yet supported"` error
when using `model_output="probability"` directly, even when no feature is
truly categorical. The approach used here avoids that issue entirely while
still producing SHAP values that satisfy the additivity property
(`base_value + sum(shap_values) = prediction`, in log-odds space).

---

## ⚖️ Fairness & Bias

The training script compares model accuracy and recall across:
- **Gender groups** (Female, Male)
- **Age brackets** (10 groups, `[0-10)` through `[90-100)`)

Groups with a >10 percentage-point accuracy gap vs. the overall accuracy are
flagged with a `⚠️ BIAS ALERT` in the console output.

> **Note:** This is an illustrative, easy-to-read fairness check for a
> portfolio project. Production systems should use formal fairness metrics
> (e.g. equalized odds, demographic parity, calibration-by-group) and ideally
> a dedicated library such as `fairlearn` or `aif360`.

---

## 🔧 Environment Variables

| Variable | Default | Description |
|---|---|---|
| `API_URL` | `http://localhost:8000` | FastAPI base URL used by the Streamlit app |
| `PYTHONPATH` | `/app` | Set automatically inside Docker |

---

## ⚕️ Disclaimer

This system is built for **clinical decision support research** and
**educational / portfolio** purposes only. It is **not a substitute for
physician judgment** and must not be used as the sole basis for real clinical
decisions.

---

## 📜 License & Data Source

MIT License.
Dataset: [UCI Machine Learning Repository — Diabetes 130-US Hospitals for Years 1999–2008](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008)
