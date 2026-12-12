"""Tests for the REST API, with a small model trained on synthetic data (no real data needed)."""

import importlib
import json

import joblib
import pytest
from fastapi.testclient import TestClient

from src import features, train_lgbm
from tests.test_lgbm import make_step_dataset

LATE_CLIENT = {
    "limit_bal": 50000, "age": 35,
    "pay_1": 2, "pay_2": 2, "pay_3": 0, "pay_4": 0, "pay_5": 0, "pay_6": 0,
    "bill_amt1": 46000, "bill_amt2": 45000, "bill_amt3": 44000,
    "bill_amt4": 30000, "bill_amt5": 29000, "bill_amt6": 28000,
    "pay_amt1": 0, "pay_amt2": 1500, "pay_amt3": 1500,
    "pay_amt4": 1000, "pay_amt5": 1000, "pay_amt6": 1000,
}


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    df = make_step_dataset(3_000)
    X_train, _, y_train, _ = features.split_train_test(df)
    model = train_lgbm.build_model(n_estimators=100).fit(X_train, y_train)
    model_file = tmp_path_factory.mktemp("models") / "model.joblib"
    joblib.dump(model, model_file)
    # the info file that src.registry writes next to the model
    (model_file.parent / "model_info.json").write_text(json.dumps({"name": "test-model", "version": 7}))

    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("MODEL_PATH", str(model_file))
        from src import api
        importlib.reload(api)  # re-read MODEL_PATH
        with TestClient(api.app) as test_client:  # "with" runs the startup (lifespan)
            yield test_client


def test_health(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok", "model_loaded": True, "model_name": "test-model", "model_version": 7,
    }


def test_demo_page_is_served(client):
    response = client.get("/")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "Explainable credit scoring" in response.text


def test_late_client_is_refused_with_reasons(client):
    response = client.post("/predict", json=LATE_CLIENT)

    assert response.status_code == 200
    body = response.json()
    assert 0 <= body["probability_of_default"] <= 1
    assert body["decision"] == "refuse"
    assert body["model_version"] == 7  # every answer says which model produced it
    assert body["risk_up"][0]["text"] == "2 months late in September"


def test_on_time_client_is_accepted(client):
    response = client.post("/predict", json={**LATE_CLIENT, "pay_1": 0, "pay_2": 0})

    assert response.json()["decision"] == "accept"


@pytest.mark.parametrize(
    "bad_field",
    [{"age": 15}, {"pay_1": 12}, {"limit_bal": 0}, {"pay_amt1": -100}, {"age": "thirty"}],
)
def test_invalid_input_is_rejected(client, bad_field):
    response = client.post("/predict", json={**LATE_CLIENT, **bad_field})

    assert response.status_code == 422  # Unprocessable Entity: Pydantic refused the request


def test_missing_field_is_rejected(client):
    incomplete = {key: value for key, value in LATE_CLIENT.items() if key != "pay_1"}

    assert client.post("/predict", json=incomplete).status_code == 422


def test_api_stays_light():
    # The Docker image only installs requirements-api.txt: the API must not import MLflow or DuckDB.
    import subprocess
    import sys

    code = "import sys, src.api; print([m for m in ('mlflow', 'duckdb') if m in sys.modules])"
    output = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert output.strip() == "[]"
