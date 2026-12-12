"""Experiment tracking with MLflow.

Every training run is recorded with its parameters, metrics and the trained model,
so that runs can be compared later in the MLflow web interface instead of copying
numbers by hand. Start the interface from the project root with:
    mlflow ui --backend-store-uri sqlite:///mlflow.db
then open http://127.0.0.1:5000
"""

import os

# MLflow sends anonymous usage statistics by default: we switch that off.
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")

import mlflow  # noqa: E402  (imported after the setting above on purpose)
import mlflow.sklearn  # noqa: E402
from mlflow.models import infer_signature  # noqa: E402

# Runs are stored in a local SQLite database (one file, mlflow.db, ignored by git).
# The environment variable lets the tests use a temporary database instead.
TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
EXPERIMENT_NAME = "credit-scoring"


def start_run(run_name: str):
    """Open an MLflow run inside the project's experiment. Use it with `with`."""
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)
    return mlflow.start_run(run_name=run_name)


def log_model(model, X_example, trusted_types: list[str] | None = None) -> None:
    """Save the trained model inside the current run, with a few rows as an input example.

    - The input example lets MLflow record the model's "signature" (expected columns and types),
      which the API will rely on later. Columns are declared as decimals (float64): an integer
      column cannot hold a missing value, so a single empty field would be rejected otherwise.
    - pyfunc_predict_fn="predict_proba": when the model is loaded back from MLflow, it returns
      probabilities of default (what a bank needs), not just 0/1.
    - MLflow saves scikit-learn models with skops, a format that refuses to load unknown Python
      types (unlike pickle, which can run any code hidden in a file). Types from other libraries,
      such as LightGBM, must be declared as trusted.
    """
    example = X_example.head(5).astype("float64")
    mlflow.sklearn.log_model(
        model,
        name="model",
        input_example=example,
        signature=infer_signature(example, model.predict_proba(example)),
        pyfunc_predict_fn="predict_proba",
        skops_trusted_types=trusted_types,
    )
