#!/bin/bash
# docker-entrypoint.sh
# Orchestrates model training -> API startup -> UI startup inside the container.
# Used when running the image standalone (docker run -p 8000:8000 -p 8501:8501 ...).
# When using docker-compose.yml, each service overrides this with its own `command`.

set -e

echo "=============================================="
echo "  Clinical Decision Support System (CDSS)"
echo "=============================================="

# ── Step 1: Train model if artifacts don't exist ──────────────────────────────
MODEL_PATH="/app/model/artifacts/xgb_model.pkl"

if [ ! -f "$MODEL_PATH" ]; then
    echo ""
    echo "[STEP 1/3] No trained model found — starting training..."
    echo "  (Downloads the UCI dataset on first run; may take a few minutes)"
    echo ""
    python model/train.py
    echo ""
    echo "[STEP 1/3] Training complete ✓"
else
    echo "[STEP 1/3] Model already trained — skipping ✓"
fi

# ── Step 2: Start FastAPI backend in background ───────────────────────────────
echo ""
echo "[STEP 2/3] Starting FastAPI backend on port 8000..."
uvicorn api.main:app --host 0.0.0.0 --port 8000 --workers 2 &
API_PID=$!

echo "  Waiting for API to become ready..."
for i in $(seq 1 20); do
    if curl -sf http://localhost:8000/ > /dev/null 2>&1; then
        echo "  FastAPI is ready ✓ (http://localhost:8000)"
        break
    fi
    sleep 2
done

# ── Step 3: Start Streamlit frontend (foreground) ─────────────────────────────
echo ""
echo "[STEP 3/3] Starting Streamlit frontend on port 8501..."
echo "  Open: http://localhost:8501"
echo ""
echo "=============================================="

streamlit run frontend/app.py \
    --server.port 8501 \
    --server.address 0.0.0.0 \
    --server.headless true \
    --browser.gatherUsageStats false

# If Streamlit exits, also stop the API process
kill "$API_PID" 2>/dev/null || true
