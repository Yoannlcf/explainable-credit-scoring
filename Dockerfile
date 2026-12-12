# Image of the scoring API. Build it AFTER the pipeline: it copies the champion model (models/lgbm.joblib + model_info.json).
#   python -m src.pipeline
#   docker compose up --build
FROM python:3.14-slim

# LightGBM needs the OpenMP library (libgomp), which the slim image does not include.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Dependencies first: this layer is cached and only rebuilt when requirements-api.txt changes.
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

# Then the code and the trained model.
COPY src/ src/
COPY models/lgbm.joblib models/model_info.json models/

# Do not run as root: if the API were ever compromised, the attacker would have fewer rights.
# chmod: COPY keeps the files' permissions from your computer; make sure every user can read them.
RUN useradd --create-home appuser && chmod -R a+rX /app
USER appuser

EXPOSE 8000

# Docker calls /health every 30 s and marks the container "unhealthy" if it stops answering.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
