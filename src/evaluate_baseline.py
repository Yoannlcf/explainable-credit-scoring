"""Evaluate the baseline beyond ranking: calibration and business decision threshold.

Run from the project root (after src.train_baseline):
    python -m src.evaluate_baseline
"""

from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # draw into a file, no window needed (works in CI and Docker too)
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import cross_val_predict

from src.calibration import brier_score, calibration_table
from src.clean import CLEAN_PATH
from src.features import split_train_test
from src.threshold import COST_FALSE_NEGATIVE, best_threshold, decision_summary
from src.train_baseline import MODEL_PATH, build_model

FIGURE_PATH = Path("docs") / "calibration_baseline.png"


def plot_calibration(table: pd.DataFrame, path: Path) -> None:
    """Reliability curve: predicted PD (x) against observed default rate (y) per decile."""
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="perfect calibration")
    ax.plot(table["predicted_pd"], table["observed_rate"], marker="o", label="logistic regression")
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
    model = joblib.load(MODEL_PATH)
    proba_test = model.predict_proba(X_test)[:, 1]

    # 1. Calibration
    print(f"Brier score on test: {brier_score(y_test, proba_test)}")
    print(f"(reference: always predicting {y_train.mean():.1%} gives "
          f"{brier_score(y_test, [y_train.mean()] * len(y_test))})\n")
    table = calibration_table(y_test, proba_test)
    print("Calibration by decile of predicted PD (test set):")
    print(table.to_string(), "\n")
    plot_calibration(table, FIGURE_PATH)
    print(f"Reliability curve saved to {FIGURE_PATH}\n")

    # 2. Decision threshold, chosen WITHOUT looking at the test set.
    # cross_val_predict: the training set is cut into 5 parts; each part is predicted by a model
    # trained on the other 4. Every training client gets an "out-of-fold" PD, like unseen data.
    proba_oof = cross_val_predict(build_model(), X_train, y_train, cv=5, method="predict_proba")[:, 1]
    threshold = best_threshold(y_train, proba_oof)
    print(f"Best threshold (cost of a missed defaulter = {COST_FALSE_NEGATIVE:g}x a refused good client): "
          f"{threshold}\n")

    print("Decisions on the test set:")
    rows = [decision_summary(y_test, proba_test, t) for t in (0.5, threshold)]
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
