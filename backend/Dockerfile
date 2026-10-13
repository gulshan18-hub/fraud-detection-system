# Single-stage is enough here: psycopg2-binary and every ML dependency
# (pandas/numpy/scikit-learn/joblib) ship prebuilt manylinux wheels, so no
# compiler toolchain is needed in the image.
FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
        libpq5 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Model artifacts are mounted at runtime (see docker-compose.yml's
# `volumes:` for the backend service), not baked into the image -- so a
# retrained model can be deployed without rebuilding the API image. See
# the IMPORTANT ML ENGINEERING REQUIREMENT note in ml/src/train.py: the
# API only ever loads a saved model, never trains one itself.
ENV MODEL_DIR=/app/ml_models

RUN mkdir -p /app/ml_models \
    && useradd --create-home --uid 1000 appuser \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=3)" || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
