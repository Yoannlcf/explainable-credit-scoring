"""Tests for MLflow tracking, on a temporary database (the real mlflow.db is never touched)."""

import mlflow
import numpy as np
import pandas as pd

from src import tracking, train_baseline
from src.features import FEATURES


def make_training_data(n: int = 300) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(0)
    X = pd.DataFrame({col: rng.integers(1, 4, n) for col in FEATURES})
    y = pd.Series((X["pay_1"] > 2).astype(int))
    return X, y


def test_run_records_params_metrics_and_a_reloadable_model(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # MLflow writes its files in the current folder
    monkeypatch.setattr(tracking, "TRACKING_URI", f"sqlite:///{tmp_path / 'test.db'}")
    X, y = make_training_data()
    model = train_baseline.build_model().fit(X, y)

    with tracking.start_run("test_run") as run:
        mlflow.log_param("model_type", "logistic_regression")
        mlflow.log_metric("test_auc", 0.75)
        tracking.log_model(model, X)

    saved = mlflow.get_run(run.info.run_id)
    assert saved.data.params["model_type"] == "logistic_regression"
    assert saved.data.metrics["test_auc"] == 0.75

    # The logged model, loaded back the way the API will do it, returns probabilities.
    logged = mlflow.search_logged_models(experiment_ids=[run.info.experiment_id], output_format="list")
    reloaded = mlflow.pyfunc.load_model(f"models:/{logged[0].model_id}")
    proba = reloaded.predict(X.head(3).astype("float64"))
    assert proba.shape == (3, 2)
    assert np.allclose(proba.sum(axis=1), 1.0)
