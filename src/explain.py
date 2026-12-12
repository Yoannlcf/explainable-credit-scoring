"""Explain the LightGBM model globally with SHAP.

SHAP (SHapley Additive exPlanations) splits each prediction into contributions, one per feature:

    model output for a client = base value + contribution(pay_1) + contribution(limit_bal) + ...

- The base value is the average model output over all clients.
- A positive contribution pushes this client's risk UP, a negative one pushes it DOWN.
- For LightGBM, contributions are in log-odds (the scale the trees add up on), not in %.

Averaging the absolute contributions over many clients gives a GLOBAL view: which features
drive the model's decisions, and in which direction.

Run from the project root (after src.train_lgbm):
    python -m src.explain
"""

from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # draw into files, no window needed
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import shap

from src.clean import CLEAN_PATH
from src.features import split_train_test
from src.tracking import start_run
from src.train_lgbm import MODEL_PATH

DOCS = Path("docs")
SUMMARY_PATH = DOCS / "shap_summary.png"
DEPENDENCE_PATH = DOCS / "shap_dependence_pay_1.png"


def shap_values(model, X: pd.DataFrame) -> shap.Explanation:
    """SHAP values of a tree model for every client (row) and feature (column).

    TreeExplainer computes exact Shapley values for decision trees, in seconds.
    """
    return shap.TreeExplainer(model)(X)


def global_importance(explanation: shap.Explanation) -> pd.Series:
    """Mean absolute SHAP value per feature: how much it moves predictions on average."""
    values = np.abs(explanation.values).mean(axis=0)
    return pd.Series(values, index=explanation.feature_names).sort_values(ascending=False)


def main() -> None:
    df = pd.read_parquet(CLEAN_PATH)
    _, X_test, _, _ = split_train_test(df)
    model = joblib.load(MODEL_PATH)

    explanation = shap_values(model, X_test)
    base_value = float(np.atleast_1d(explanation.base_values)[0])
    print(f"Base value: {base_value:.3f} log-odds = {1 / (1 + np.exp(-base_value)):.1%} probability of default\n")

    importance = global_importance(explanation)
    print("Global importance (mean |SHAP|, in log-odds), test set:")
    print(importance.round(3).to_string(), "\n")

    # How pay_1 acts: average contribution for each value of pay_1.
    contribution = pd.Series(explanation[:, "pay_1"].values, index=X_test.index)
    by_value = contribution.groupby(X_test["pay_1"]).agg(["count", "mean"]).round(3)
    print("Average SHAP contribution of pay_1 by value (positive = riskier):")
    print(by_value.to_string())

    DOCS.mkdir(exist_ok=True)

    # 1. Beeswarm: one dot per client and feature. x = contribution, colour = feature value.
    shap.plots.beeswarm(explanation, max_display=12, show=False)
    plt.title("What drives the predicted risk (LightGBM, test set)")
    plt.tight_layout()
    plt.savefig(SUMMARY_PATH, dpi=120)
    plt.close("all")

    # 2. Dependence plot: contribution of pay_1 according to its value.
    shap.plots.scatter(explanation[:, "pay_1"], show=False)
    plt.title("Effect of September repayment status (pay_1)")
    plt.tight_layout()
    plt.savefig(DEPENDENCE_PATH, dpi=120)
    plt.close("all")
    print(f"\nFigures saved to {SUMMARY_PATH} and {DEPENDENCE_PATH}")

    with start_run("shap_global"):
        mlflow.log_dict(importance.round(4).to_dict(), "shap_global_importance.json")
        mlflow.log_artifact(str(SUMMARY_PATH))
        mlflow.log_artifact(str(DEPENDENCE_PATH))


if __name__ == "__main__":
    main()
