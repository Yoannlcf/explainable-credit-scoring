"""Tests for the model registry, on a temporary MLflow database (the real mlflow.db is never touched)."""

import json

import mlflow

from src import registry, tracking, train_lgbm
from src.features import split_train_test
from tests.test_lgbm import make_step_dataset

GOOD = {"test_auc": 0.78, "test_gini": 0.56, "test_brier": 0.135}


def test_gates_pass_for_a_good_model():
    assert registry.check_gates(GOOD) == []


def test_gates_catch_a_weak_or_badly_calibrated_model():
    failed = registry.check_gates({**GOOD, "test_auc": 0.70, "test_brier": 0.20})
    assert len(failed) == 2


def test_first_good_model_becomes_champion():
    promote, reason = registry.should_promote(GOOD, champion=None)
    assert promote
    assert "first" in reason


def test_challenger_must_beat_the_champion():
    assert registry.should_promote({**GOOD, "test_gini": 0.57}, champion=GOOD)[0]
    assert not registry.should_promote(GOOD, champion=GOOD)[0]  # a tie keeps the champion


def test_a_model_failing_the_gates_is_never_promoted():
    promote, reason = registry.should_promote({**GOOD, "test_auc": 0.6}, champion=None)
    assert not promote
    assert "gates" in reason


def log_training_run(X, y, metrics):
    """A fake 'lightgbm' training run: a small model and its test metrics."""
    model = train_lgbm.build_model(n_estimators=20).fit(X, y)
    with tracking.start_run(registry.TRAINING_RUN_NAME):
        mlflow.log_metrics(metrics)
        tracking.log_model(model, X, trusted_types=train_lgbm.TRUSTED_TYPES)


def test_register_promote_and_export(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # MLflow writes its artifacts in the current folder
    uri = f"sqlite:///{tmp_path / 'test.db'}"
    monkeypatch.setattr(tracking, "TRACKING_URI", uri)
    monkeypatch.setattr(registry, "TRACKING_URI", uri)
    monkeypatch.setattr(registry, "LGBM_MODEL_PATH", tmp_path / "models" / "lgbm.joblib")
    monkeypatch.setattr(registry, "MODEL_INFO_PATH", tmp_path / "models" / "model_info.json")
    X, _, y, _ = split_train_test(make_step_dataset(1_000))

    log_training_run(X, y, GOOD)
    registry.main()  # version 1: first model, becomes champion
    log_training_run(X, y, {**GOOD, "test_gini": 0.50})
    registry.main()  # version 2: worse, rejected

    client = mlflow.MlflowClient()
    assert int(client.get_model_version_by_alias(registry.MODEL_NAME, registry.ALIAS).version) == 1
    rejected = client.get_model_version(registry.MODEL_NAME, 2)
    assert rejected.tags["promotion"] == "rejected"

    info = json.loads((tmp_path / "models" / "model_info.json").read_text())
    assert info["version"] == 1
    assert (tmp_path / "models" / "lgbm.joblib").exists()
