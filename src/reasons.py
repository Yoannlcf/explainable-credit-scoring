"""Reason codes: the main reasons behind ONE client's score, in plain language.

When a bank refuses a loan, it must be able to tell the client why. In the EU, the GDPR and
the Consumer Credit Directive (2023/2225) give consumers the right to an explanation of an
automated credit decision. The SHAP contributions of a single client are exactly that:
the features that pushed HIS risk up or down, and by how much.

Run from the project root (after src.train_lgbm):
    python -m src.reasons
"""

from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.clean import CLEAN_PATH
from src.features import split_train_test
from src.train_lgbm import MODEL_PATH

# Threshold found in src.evaluate for LightGBM (missed defaulter = 5x a refused good client).
THRESHOLD = 0.18
WATERFALL_PATH = Path("docs") / "shap_waterfall_client.png"

# Index 1 = September 2005 (most recent month) ... 6 = April 2005.
MONTHS = {1: "September", 2: "August", 3: "July", 4: "June", 5: "May", 6: "April"}


def describe(feature: str, value: float) -> str:
    """Turn one feature and its value into a sentence a client can understand."""
    value = int(value)
    if feature.startswith("pay_amt"):
        return f"paid NT${value:,} in {MONTHS[int(feature[-1])]}"
    if feature.startswith("bill_amt"):
        return f"bill of NT${value:,} in {MONTHS[int(feature[-1])]}"
    if feature.startswith("pay_"):
        month = MONTHS[int(feature[-1])]
        if value <= 0:
            return f"no payment delay in {month}"  # -2, -1 and 0 all mean "not late"
        return f"{value} month{'s' if value > 1 else ''} late in {month}"
    if feature == "limit_bal":
        return f"credit limit of NT${value:,}"
    if feature == "age":
        return f"age {value}"
    return f"{feature} = {value}"


def to_probability(log_odds: float) -> float:
    return float(1 / (1 + np.exp(-log_odds)))


def explain_client(model, client: pd.DataFrame, n_reasons: int = 4, explainer=None) -> dict:
    """Probability, decision and main reasons for one client (a DataFrame with one row).

    Reasons are sorted by the size of their SHAP contribution (in log-odds):
    - risk_up: features that pushed this client's risk ABOVE the average client;
    - risk_down: features that pulled it BELOW.
    Pass an explainer built once (shap.TreeExplainer(model)) to explain many clients quickly.
    """
    explainer = explainer or shap.TreeExplainer(model)
    explanation = explainer(client)
    contributions = pd.Series(explanation.values[0], index=client.columns)
    base = float(np.atleast_1d(explanation.base_values)[0])
    probability = to_probability(base + contributions.sum())

    def reasons(series: pd.Series) -> list[dict]:
        return [
            {
                "feature": feature,
                "value": float(client.iloc[0][feature]),
                "contribution": round(float(contribution), 3),
                "text": describe(feature, client.iloc[0][feature]),
            }
            for feature, contribution in series.items()
        ]

    up = contributions[contributions > 0].sort_values(ascending=False).head(n_reasons)
    down = contributions[contributions < 0].sort_values().head(n_reasons)
    return {
        "probability_of_default": round(probability, 4),
        "decision": "refuse" if probability >= THRESHOLD else "accept",
        "average_client_probability": round(to_probability(base), 4),
        "risk_up": reasons(up),
        "risk_down": reasons(down),
    }


def print_report(title: str, result: dict) -> None:
    print(f"===== {title} =====")
    print(f"Probability of default: {result['probability_of_default']:.1%} "
          f"(average client: {result['average_client_probability']:.1%}) -> {result['decision'].upper()}")
    print("  Raises the risk:")
    for r in result["risk_up"]:
        print(f"    +{r['contribution']:.2f}  {r['text']}")
    print("  Lowers the risk:")
    for r in result["risk_down"]:
        print(f"    {r['contribution']:.2f}  {r['text']}")
    print()


def main() -> None:
    df = pd.read_parquet(CLEAN_PATH)
    _, X_test, _, _ = split_train_test(df)
    model = joblib.load(MODEL_PATH)
    explainer = shap.TreeExplainer(model)  # built once, reused for every client

    proba = pd.Series(model.predict_proba(X_test)[:, 1], index=X_test.index)
    examples = {
        "Riskiest client of the test set": proba.idxmax(),
        "Safest client of the test set": proba.idxmin(),
        f"Borderline client (closest to the {THRESHOLD} threshold)": (proba - THRESHOLD).abs().idxmin(),
    }
    for title, row in examples.items():
        print_report(f"{title} (id {df.loc[row, 'id']})", explain_client(model, X_test.loc[[row]], explainer=explainer))

    # Waterfall: how the riskiest client's score is built, step by step from the base value.
    explanation = explainer(X_test.loc[[examples["Riskiest client of the test set"]]])
    shap.plots.waterfall(explanation[0], max_display=10, show=False)
    plt.title("Why this client is scored as very risky")
    plt.tight_layout()
    WATERFALL_PATH.parent.mkdir(exist_ok=True)
    plt.savefig(WATERFALL_PATH, dpi=120)
    plt.close("all")
    print(f"Waterfall chart saved to {WATERFALL_PATH}")


if __name__ == "__main__":
    main()
