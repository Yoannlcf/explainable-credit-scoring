"""MLflow model registry: version every trained LightGBM model, promote the best one to production.

The registry is the bank's catalogue of models. Each training run gives a new VERSION of the
registered model "credit-default-lgbm". The alias "champion" points to the version used in
production. A new version (the "challenger") only takes the alias if:
1. it passes the minimum quality gates (AUC and Brier score on the test set);
2. it ranks clients better than the current champion (higher Gini).
Otherwise the champion stays in place: retraining can never silently degrade production.

The API does not import MLflow (its Docker image stays small). So the champion is exported to
models/lgbm.joblib, with models/model_info.json saying which version it is.

Run from the project root (after src.train_lgbm):
    python -m src.registry
"""

import json
from datetime import datetime, timezone

import joblib
import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from src.config import LGBM_MODEL_PATH, MODEL_INFO_PATH
from src.tracking import EXPERIMENT_NAME, TRACKING_URI

MODEL_NAME = "credit-default-lgbm"
ALIAS = "champion"
TRAINING_RUN_NAME = "lightgbm"

# Minimum quality to go to production, measured on the test set.
GATES = {
    "test_auc": (">=", 0.75),    # ranking: clearly better than the logistic baseline (0.71)
    "test_brier": ("<=", 0.15),  # probabilities: better than predicting 22% for everyone (0.172)
}


def check_gates(metrics: dict[str, float], gates: dict = GATES) -> list[str]:
    """The list of failed gates (empty list = every gate passed)."""
    failed = []
    for name, (direction, limit) in gates.items():
        value = metrics.get(name)
        ok = value is not None and (value >= limit if direction == ">=" else value <= limit)
        if not ok:
            failed.append(f"{name} = {value} (must be {direction} {limit})")
    return failed


def should_promote(challenger: dict[str, float], champion: dict[str, float] | None) -> tuple[bool, str]:
    """Champion / challenger decision, with the reason (written in the registry)."""
    failed = check_gates(challenger)
    if failed:
        return False, "failed quality gates: " + "; ".join(failed)
    if champion is None:
        return True, "first model to pass the quality gates"
    if challenger["test_gini"] > champion["test_gini"]:
        return True, f"Gini {challenger['test_gini']:.4f} beats the champion's {champion['test_gini']:.4f}"
    return False, f"Gini {challenger['test_gini']:.4f} does not beat the champion's {champion['test_gini']:.4f}"


def latest_training_run():
    """The most recent LightGBM training run of the experiment."""
    experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
    runs = mlflow.search_runs(
        [experiment.experiment_id],
        filter_string=f"attributes.run_name = '{TRAINING_RUN_NAME}'",
        order_by=["attributes.start_time DESC"],
        max_results=1,
        output_format="list",
    )
    if not runs:
        raise RuntimeError("No LightGBM run found: run `python -m src.train_lgbm` first.")
    return runs[0]


def register(run) -> "mlflow.entities.model_registry.ModelVersion":
    """Add the model logged by this run as a new version of MODEL_NAME."""
    logged = mlflow.search_logged_models(
        experiment_ids=[run.info.experiment_id],
        filter_string=f"source_run_id = '{run.info.run_id}'",
        output_format="list",
    )
    return mlflow.register_model(f"models:/{logged[0].model_id}", MODEL_NAME)


def current_champion(client: MlflowClient):
    """The version behind the alias, or None if there is no champion yet."""
    try:
        return client.get_model_version_by_alias(MODEL_NAME, ALIAS)
    except MlflowException:
        return None


def export_champion(client: MlflowClient) -> dict:
    """Write the champion to models/lgbm.joblib and describe it in models/model_info.json."""
    champion = client.get_model_version_by_alias(MODEL_NAME, ALIAS)
    model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@{ALIAS}")
    LGBM_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, LGBM_MODEL_PATH)
    metrics = mlflow.get_run(champion.run_id).data.metrics
    info = {
        "name": MODEL_NAME,
        "version": int(champion.version),
        "alias": ALIAS,
        "run_id": champion.run_id,
        "test_auc": metrics.get("test_auc"),
        "test_gini": metrics.get("test_gini"),
        "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    MODEL_INFO_PATH.write_text(json.dumps(info, indent=2))
    return info


def main() -> None:
    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient()

    run = latest_training_run()
    version = register(run)
    challenger = run.data.metrics
    print(f"Registered {MODEL_NAME} version {version.version} (run {run.info.run_id[:8]}): "
          f"AUC {challenger['test_auc']:.4f}, Gini {challenger['test_gini']:.4f}, Brier {challenger['test_brier']:.4f}")

    champion = current_champion(client)
    champion_metrics = mlflow.get_run(champion.run_id).data.metrics if champion else None
    if champion:
        print(f"Current champion: version {champion.version}, Gini {champion_metrics['test_gini']:.4f}")

    promote, reason = should_promote(challenger, champion_metrics)
    # Keep the decision in the registry itself: anyone can see why a version went (or not) to production.
    client.set_model_version_tag(MODEL_NAME, version.version, "promotion", "accepted" if promote else "rejected")
    client.set_model_version_tag(MODEL_NAME, version.version, "promotion_reason", reason)
    if promote:
        client.set_registered_model_alias(MODEL_NAME, ALIAS, version.version)
        print(f"Promoted version {version.version} to '{ALIAS}': {reason}")
    else:
        print(f"Version {version.version} NOT promoted: {reason}")

    if current_champion(client) is None:
        raise RuntimeError("No model passes the quality gates: nothing can go to production.")
    info = export_champion(client)
    print(f"Champion version {info['version']} exported to {LGBM_MODEL_PATH} and {MODEL_INFO_PATH}")


if __name__ == "__main__":
    main()
