"""Drift monitoring with the Population Stability Index (PSI).

A model is trained on yesterday's clients. If tomorrow's clients look different (a recession,
a new marketing campaign...), its predictions may no longer be reliable. Defaults are only known
months later, so a bank cannot wait for them: it watches the INPUTS instead, every month.

PSI compares the distribution of one variable in a reference population (the training set)
with a current population, bin by bin:

    PSI = sum over bins of (current % - reference %) * ln(current % / reference %)

Usual reading in credit risk:
    PSI < 0.10         stable
    0.10 <= PSI < 0.25 moderate shift: investigate
    PSI >= 0.25        major shift: the model should be reviewed

This dataset has no dates, so we cannot watch real months. Instead we compare the training set
with the test set (same population: PSI should be ~0), and with test clients RESAMPLED to imitate
two realistic shifts. Their real outcomes are known, so we can also check what the drift does to
the model's accuracy.

Run from the project root (after src.train_lgbm):
    python -m src.drift
"""

from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # draw into a file, no window needed
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd

from src.config import CLEAN_PATH, LGBM_MODEL_PATH
from src.features import FEATURES, split_train_test
from src.metrics import credit_metrics
from src.reasons import THRESHOLD
from src.tracking import start_run

FIGURE_PATH = Path("docs") / "drift.png"
MODERATE, MAJOR = 0.10, 0.25
N_BINS = 10
EPSILON = 1e-4  # replaces an empty bin's share, so that ln(0) never happens
SEED = 42


def bin_edges(reference: pd.Series, n_bins: int = N_BINS) -> np.ndarray:
    """Bin edges taken from the REFERENCE population only, then reused for every new month.

    - Few distinct values (like pay_1, from -2 to 8): one bin per value.
    - Otherwise: deciles of the reference, so each bin holds ~10% of the reference clients.
    The two outer edges are opened to -inf / +inf so that new extreme values still fall in a bin.
    """
    values = np.sort(reference.dropna().unique())
    if len(values) <= n_bins:
        edges = (values[:-1] + values[1:]) / 2  # cut halfway between two consecutive values
    else:
        edges = np.unique(np.quantile(reference.dropna(), np.linspace(0, 1, n_bins + 1))[1:-1])
    return np.concatenate([[-np.inf], edges, [np.inf]])


def shares(values: pd.Series, edges: np.ndarray) -> np.ndarray:
    """Share of the population in each bin."""
    counts, _ = np.histogram(values.dropna(), bins=edges)
    return counts / counts.sum()


def psi(reference: pd.Series, current: pd.Series, n_bins: int = N_BINS) -> float:
    """Population Stability Index of one variable (0 = identical distributions)."""
    edges = bin_edges(reference, n_bins)
    ref = np.clip(shares(reference, edges), EPSILON, None)
    cur = np.clip(shares(current, edges), EPSILON, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def status(value: float) -> str:
    """Traffic light used in credit risk monitoring."""
    if value >= MAJOR:
        return "major shift"
    if value >= MODERATE:
        return "moderate shift"
    return "stable"


def drift_report(reference: pd.DataFrame, current: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """PSI of each column, the most shifted first."""
    rows = [{"variable": c, "psi": psi(reference[c], current[c])} for c in columns]
    report = pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)
    report["status"] = report["psi"].map(status)
    return report


def resample(df: pd.DataFrame, weights: np.ndarray, n: int | None = None, seed: int = SEED) -> pd.DataFrame:
    """Draw clients with replacement, each with a probability proportional to its weight.

    A weight of 3 makes a type of client three times more frequent than in the original data:
    a simple way to build a shifted population whose real outcomes are still known.
    """
    rng = np.random.default_rng(seed)
    p = np.asarray(weights, dtype=float)
    index = rng.choice(df.index, size=n or len(df), replace=True, p=p / p.sum())
    return df.loc[index]


def scenarios(test: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """The populations compared with the training set."""
    late = (test["pay_1"] >= 1).to_numpy()
    young_low_limit = ((test["age"] <= 30) & (test["limit_bal"] <= 100_000)).to_numpy()
    return {
        # same population as training: a sanity check, every PSI should be close to 0
        "test set (no drift)": test,
        # an economic downturn: clients late on their last payment become 3 times more frequent
        "recession": resample(test, np.where(late, 3.0, 1.0)),
        # a student card campaign: young clients with a small credit limit become 4 times more frequent
        "young clients campaign": resample(test, np.where(young_low_limit, 4.0, 1.0)),
    }


def plot_scenarios(reports: dict[str, pd.DataFrame], path: Path, top: int = 8) -> None:
    """Most shifted variables of each scenario, with the two warning levels."""
    fig, axes = plt.subplots(1, len(reports), figsize=(13, 4), sharex=True)
    for ax, (name, report) in zip(axes, reports.items()):
        head = report.head(top).iloc[::-1]  # largest at the top
        colors = ["tab:red" if v >= MAJOR else "tab:orange" if v >= MODERATE else "tab:green" for v in head["psi"]]
        ax.barh(head["variable"], head["psi"], color=colors)
        ax.axvline(MODERATE, color="tab:orange", linestyle="--", linewidth=1)
        ax.axvline(MAJOR, color="tab:red", linestyle="--", linewidth=1)
        ax.set_title(name)
        ax.set_xlabel("PSI vs training set")
    fig.suptitle("Population Stability Index: most shifted variables (dashed lines: 0.10 and 0.25)")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> None:
    df = pd.read_parquet(CLEAN_PATH)
    X_train, X_test, y_train, y_test = split_train_test(df)
    model = joblib.load(LGBM_MODEL_PATH)

    # Reference = training clients, with the score the model gives them.
    reference = X_train.assign(score=model.predict_proba(X_train)[:, 1])
    test = X_test.assign(default=y_test)

    reports, summary = {}, []
    for name, current in scenarios(test).items():
        current = current.assign(score=model.predict_proba(current[FEATURES])[:, 1])
        reports[name] = drift_report(reference, current, FEATURES + ["score"])
        score_psi = float(reports[name].set_index("variable").loc["score", "psi"])
        summary.append({
            "population": name,
            "score_psi": score_psi,
            "score_status": status(score_psi),
            "variables_shifted": int((reports[name]["psi"] >= MODERATE).sum()),
            "default_rate": current["default"].mean(),
            "mean_predicted_pd": current["score"].mean(),
            "approval_rate": (current["score"] < THRESHOLD).mean(),
            "auc": credit_metrics(current["default"], current["score"])["auc"],
        })
        print(f"===== {name} =====")
        print(reports[name].head(6).to_string(index=False, float_format="{:.3f}".format), "\n")

    summary = pd.DataFrame(summary)
    print("What the drift does to the model (real outcomes are known here):")
    print(summary.to_string(index=False, float_format="{:.3f}".format), "\n")

    plot_scenarios(reports, FIGURE_PATH)
    print(f"Figure saved to {FIGURE_PATH}")

    with start_run("drift"):
        mlflow.log_params({"n_bins": N_BINS, "moderate": MODERATE, "major": MAJOR})
        for row in summary.itertuples():
            key = row.population.split(" (")[0].replace(" ", "_")
            mlflow.log_metric(f"{key}_score_psi", row.score_psi)
        mlflow.log_table(summary, "drift_summary.json")
        mlflow.log_artifact(str(FIGURE_PATH))


if __name__ == "__main__":
    main()
