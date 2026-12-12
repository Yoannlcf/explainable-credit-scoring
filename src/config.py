"""Every file path of the project, in one place.

Light on purpose (no heavy import): the API can read it without loading MLflow, DuckDB...
"""

from pathlib import Path

DATA_DIR = Path("data")
RAW_PATH = DATA_DIR / "raw" / "credit_default.parquet"
CLEAN_PATH = DATA_DIR / "processed" / "credit_clean.parquet"

MODELS_DIR = Path("models")
BASELINE_MODEL_PATH = MODELS_DIR / "baseline_logreg.joblib"
LGBM_MODEL_PATH = MODELS_DIR / "lgbm.joblib"
MODEL_INFO_PATH = MODELS_DIR / "model_info.json"  # which registry version models/lgbm.joblib is
