"""Compare the trained models on calibration and business decisions.

Replaces src/evaluate_baseline.py: the same analysis, for every model at once.

Run from the project root (after src.train_baseline and src.train_lgbm):
    python -m src.evaluate
"""

from pathlib import Path

import joblib
import matplotlib
import mlflow

matplotlib.use("Agg")  # draw into a file, no window needed (works in CI and Docker too)
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import cross_val_predict

from src.calibration import brier_score, calibration_table
from src.clean import CLEAN_PATH
from src.features import split_train_test
from src.tracking import start_run
from src.threshold import COST_FALSE_NEGATIVE, best_threshold, decision_summary
from src.train_baseline import MODEL_PATH as BASELINE_PATH
from src.train_lgbm import MODEL_PATH as LGBM_PATH

MODELS = {"logistic regression": BASELINE_PATH, "LightGBM": LGBM_PATH}
FIGURE_PATH = Path("docs") / "calibration.png"


def plot_calibration(tables: dict[str, pd.DataFrame], path: Path) -> None:
    """Reliability curves: predicted PD (x) against observed default rate (y) per decile."""
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="perfect calibration")
    for name, table in tables.items():
        ax.plot(table["predicted_pd"], table["observed_rate"], marker="o", label=name)
    ax.set_xlabel("Predicted probability of default (mean per decile)")
    ax.set_ylabel("Observed default rate")
    ax.set_title("Calibration on the test set")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> None:
    df = pd.read_parquet(CLEAN_PATH)
    X_train, X_test, y_train, y_test = split_train_test(df)

    tables, decisions = {}, []
    for name, path in MODELS.items():
        model = joblib.load(path)
        proba_test = model.predict_proba(X_test)[:, 1]

        print(f"===== {name} =====")
        print(f"Brier score on test: {brier_score(y_test, proba_test)}")
        tables[name] = calibration_table(y_test, proba_test)
        print(tables[name].to_string(), "\n")

        # Threshold chosen on out-of-fold predictions of the TRAINING set (never on test).
        # clone() makes an untrained copy of the model with the same settings.
        proba_oof = cross_val_predict(clone(model), X_train, y_train, cv=5, method="predict_proba")[:, 1]
        threshold = best_threshold(y_train, proba_oof)
        decisions.append({"model": name, **decision_summary(y_test, proba_test, threshold)})

    plot_calibration(tables, FIGURE_PATH)
    print(f"Reliability curves saved to {FIGURE_PATH}\n")

    decisions = pd.DataFrame(decisions)
    print(f"Decisions on the test set at each model's best threshold "
          f"(missed defaulter = {COST_FALSE_NEGATIVE:g}x a refused good client):")
    print(decisions.to_string(index=False))

    # Keep the comparison in MLflow too: the figure and the decision table as files.
    with start_run("evaluation"):
        mlflow.log_param("cost_false_negative", COST_FALSE_NEGATIVE)
        mlflow.log_artifact(str(FIGURE_PATH))
        mlflow.log_table(decisions, "decisions.json")


if __name__ == "__main__":
    main()
