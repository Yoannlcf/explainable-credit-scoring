"""Fairness audit: does the model treat men and women, young and old clients the same way?

The model never sees sex, marital status or education, and age is its only demographic
feature. That is not enough to call it fair: other features (credit limit, bill amounts...)
can be correlated with a group and act as a proxy. So we look at the DECISIONS, group by group,
on the test set, at the threshold used in production (src.reasons.THRESHOLD).

For each group we compare:
- calibration_gap: mean predicted PD minus observed default rate. Close to 0 means the score
  means the same thing for every group (a 20% PD is really 20% for women AND for men).
- auc: how well the model ranks clients INSIDE the group.
- approval_rate: share of clients accepted. Groups with different real default rates can
  legitimately have different approval rates, so this alone does not prove discrimination.
- good_clients_refused: share of clients who did NOT default but were refused anyway.
  This is the error that hurts a client directly: it should be similar across groups
  ("equal opportunity").

Two summary ratios:
- disparate impact = lowest approval rate / highest approval rate. Below 0.8 is the usual
  warning level (the "four-fifths rule" used by US regulators).
- refusal gap = highest minus lowest good_clients_refused.

Run from the project root (after src.train_lgbm):
    python -m src.fairness
"""

from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # draw into a file, no window needed
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import roc_auc_score

from src.config import CLEAN_PATH, LGBM_MODEL_PATH
from src.features import split_train_test
from src.metrics import credit_metrics
from src.reasons import THRESHOLD
from src.tracking import start_run
from src.train_lgbm import build_model, cross_validate

FIGURE_PATH = Path("docs") / "fairness.png"
FOUR_FIFTHS = 0.8

SEX_LABELS = {1: "male", 2: "female"}
AGE_BINS = [0, 25, 35, 45, 55, 200]
AGE_LABELS = ["25 and under", "26-35", "36-45", "46-55", "56 and over"]


def age_band(age: pd.Series) -> pd.Series:
    """Cut ages into 5 bands (25 and under, 26-35, ..., 56 and over)."""
    return pd.cut(age, bins=AGE_BINS, labels=AGE_LABELS)


def group_report(y_true, y_proba, groups, threshold: float = THRESHOLD) -> pd.DataFrame:
    """One row per group: size, real vs predicted risk, ranking quality and decisions."""
    data = pd.DataFrame({"y": np.asarray(y_true), "proba": np.asarray(y_proba), "group": np.asarray(groups)})
    rows = []
    for group, part in data.groupby("group", sort=False, observed=True):
        refused = part["proba"] >= threshold
        good = part["y"] == 0
        rows.append({
            "group": group,
            "clients": len(part),
            "default_rate": part["y"].mean(),
            "mean_predicted_pd": part["proba"].mean(),
            "calibration_gap": part["proba"].mean() - part["y"].mean(),
            # AUC needs both defaulters and non-defaulters in the group
            "auc": roc_auc_score(part["y"], part["proba"]) if part["y"].nunique() == 2 else np.nan,
            "approval_rate": (~refused).mean(),
            "good_clients_refused": refused[good].mean() if good.any() else np.nan,
        })
    order = {g: i for i, g in enumerate(pd.unique(np.asarray(groups)))}
    if isinstance(groups, pd.Series) and isinstance(groups.dtype, pd.CategoricalDtype):
        order = {g: i for i, g in enumerate(groups.cat.categories)}
    report = pd.DataFrame(rows).sort_values("group", key=lambda s: s.map(order)).reset_index(drop=True)
    return report


def disparity(report: pd.DataFrame) -> dict[str, float]:
    """Summarise a group report in three numbers (see the module docstring)."""
    return {
        "disparate_impact": report["approval_rate"].min() / report["approval_rate"].max(),
        "refusal_gap": report["good_clients_refused"].max() - report["good_clients_refused"].min(),
        "max_calibration_gap": report["calibration_gap"].abs().max(),
    }


def age_effect(model, X: pd.DataFrame) -> pd.Series:
    """Mean SHAP contribution of the `age` feature itself, per age band (in log-odds).

    It isolates the DIRECT effect of age on the score: what the model adds or removes
    only because of the client's age, everything else being equal.
    """
    explainer = shap.TreeExplainer(model)
    contributions = explainer(X).values[:, list(X.columns).index("age")]
    return pd.Series(contributions, index=X.index).groupby(age_band(X["age"]), observed=True).mean()


def retrain_without(X_train: pd.DataFrame, y_train, feature: str):
    """The same LightGBM recipe (cross-validated number of trees), trained without one feature.

    Removing a sensitive feature is called "fairness through unawareness". It is a test, not a fix:
    if other features act as proxies, the gaps between groups do not shrink, and they can even grow.
    """
    X = X_train.drop(columns=feature)
    n_trees = int(cross_validate(X, y_train)["best_n_trees"].mean())
    return build_model(n_estimators=n_trees).fit(X, y_train)


def plot_reports(reports: dict[str, pd.DataFrame], path: Path) -> None:
    """For each attribute: observed default rate, mean predicted PD and good clients refused."""
    fig, axes = plt.subplots(1, len(reports), figsize=(11, 4), sharey=True,
                             gridspec_kw={"width_ratios": [len(r) for r in reports.values()]})
    columns = {
        "default_rate": "observed default rate",
        "mean_predicted_pd": "mean predicted PD",
        "good_clients_refused": "good clients refused",
    }
    width = 0.27
    for ax, (attribute, report) in zip(np.atleast_1d(axes), reports.items()):
        x = np.arange(len(report))
        for i, (column, label) in enumerate(columns.items()):
            ax.bar(x + (i - 1) * width, report[column], width, label=label)
        ax.set_xticks(x, report["group"].astype(str))
        ax.set_title(f"By {attribute}")
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    np.atleast_1d(axes)[0].legend(loc="upper left", fontsize=8)
    fig.suptitle(f"Fairness audit on the test set (LightGBM, threshold {THRESHOLD})")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> None:
    df = pd.read_parquet(CLEAN_PATH)
    X_train, X_test, y_train, y_test = split_train_test(df)
    model = joblib.load(LGBM_MODEL_PATH)
    proba = model.predict_proba(X_test)[:, 1]

    # sex is not a model feature: we fetch it from the full data, on the same test rows
    attributes = {
        "sex": df.loc[X_test.index, "sex"].map(SEX_LABELS),
        "age": age_band(X_test["age"]),
    }

    reports, summary = {}, {}
    pd.set_option("display.float_format", "{:.3f}".format)
    for attribute, groups in attributes.items():
        reports[attribute] = group_report(y_test, proba, groups)
        summary[attribute] = disparity(reports[attribute])
        print(f"===== By {attribute} (threshold {THRESHOLD}) =====")
        print(reports[attribute].to_string(index=False))
        flag = "below" if summary[attribute]["disparate_impact"] < FOUR_FIFTHS else "above"
        print(f"disparate impact {summary[attribute]['disparate_impact']:.3f} "
              f"({flag} the {FOUR_FIFTHS} warning level), "
              f"good-client refusal gap {summary[attribute]['refusal_gap']:.3f}, "
              f"max calibration gap {summary[attribute]['max_calibration_gap']:.3f}\n")

    effect = age_effect(model, X_test)
    print("Direct effect of the age feature on the score (mean SHAP, log-odds):")
    print(effect.to_string(), "\n")

    # What if the model did not see age at all? Same threshold, so the decisions are comparable.
    print("Retraining LightGBM without age (5-fold cross-validation)...")
    without_age = retrain_without(X_train, y_train, "age")
    proba_without = without_age.predict_proba(X_test.drop(columns="age"))[:, 1]
    comparison = pd.DataFrame([
        {"model": name, "gini": credit_metrics(y_test, p)["gini"],
         **disparity(group_report(y_test, p, attributes["age"]))}
        for name, p in [("with age", proba), ("without age", proba_without)]
    ])
    print(comparison.to_string(index=False), "\n")

    plot_reports(reports, FIGURE_PATH)
    print(f"Figure saved to {FIGURE_PATH}")

    with start_run("fairness"):
        mlflow.log_param("threshold", THRESHOLD)
        for attribute, numbers in summary.items():
            mlflow.log_metrics({f"{attribute}_{name}": float(value) for name, value in numbers.items()})
            mlflow.log_table(reports[attribute].astype({"group": str}), f"fairness_{attribute}.json")
        mlflow.log_table(comparison, "without_age.json")
        mlflow.log_artifact(str(FIGURE_PATH))


if __name__ == "__main__":
    main()
