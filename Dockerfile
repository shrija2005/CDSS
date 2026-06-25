# ─────────────────────────────────────────────────────────────────────────────
# Dockerfile — Clinical Decision Support System (CDSS)
# Single-container image used by both docker-compose services and the
# standalone docker-entrypoint.sh (which runs API + UI together).
# ─────────────────────────────────────────────────────────────────────────────

FROM python:3.11-slim

LABEL maintainer="cdss-project"
LABEL description="Clinical Decision Support System — Readmission Risk Predictor"

# ── System dependencies ───────────────────────────────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# ── Working directory ─────────────────────────────────────────────────────────
WORKDIR /app

# ── Copy and install Python dependencies first (Docker layer caching) ─────────
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# ── Copy project files ────────────────────────────────────────────────────────
COPY . .

# ── Create directories used at runtime ───────────────────────────────────────
RUN mkdir -p data/plots model/artifacts

# ── Environment variables ─────────────────────────────────────────────────────
ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app
ENV API_URL=http://localhost:8000

# ── Expose ports ──────────────────────────────────────────────────────────────
#   8000 = FastAPI backend
#   8501 = Streamlit frontend
EXPOSE 8000 8501

# ── Entrypoint script ─────────────────────────────────────────────────────────
# Trains the model (if not already trained), then starts FastAPI in the
# background and Streamlit in the foreground.
COPY docker-entrypoint.sh /app/docker-entrypoint.sh
RUN chmod +x /app/docker-entrypoint.sh

ENTRYPOINT ["/app/docker-entrypoint.sh"]
