"""Tests for the LightGBM model."""

import numpy as np
import pandas as pd

from src import features, train_baseline, train_lgbm
from src.metrics import credit_metrics


def make_step_dataset(n: int = 4_000, seed: int = 0) -> pd.DataFrame:
    """Synthetic clients where the risk JUMPS once pay_1 >= 1 (like the real data),
    instead of growing steadily: a pattern that trees capture and a straight line does not."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({col: rng.integers(0, 50_000, n) for col in features.NUMERIC_FEATURES})
    df["age"] = rng.integers(21, 70, n)
    df["pay_1"] = rng.choice([-2, -1, 0, 1, 2, 8], n, p=[0.15, 0.2, 0.45, 0.1, 0.07, 0.03])
    df["education"] = rng.choice([1, 2, 3, 4], n)
    df["marriage"] = rng.choice([1, 2, 3], n)
    df["id"] = range(n)
    df["sex"] = rng.choice([1, 2], n)
    # risk: 10% if on time, 60% if late, whatever the number of months
    df["default"] = (rng.random(n) < np.where(df["pay_1"] >= 1, 0.6, 0.1)).astype(int)
    return df


def test_cross_validation_returns_one_row_per_fold():
    df = make_step_dataset(2_000)
    X_train, _, y_train, _ = features.split_train_test(df)

    cv = train_lgbm.cross_validate(X_train, y_train, n_splits=3)

    assert list(cv["fold"]) == [1, 2, 3]
    assert (cv["best_n_trees"] > 0).all()
    assert (cv["val_auc"] > 0.6).all()


def test_lgbm_handles_a_risk_jump_at_least_as_well_as_the_baseline():
    df = make_step_dataset()
    X_train, X_test, y_train, y_test = features.split_train_test(df)

    baseline = train_baseline.build_model().fit(X_train, y_train)
    lgbm = train_lgbm.build_model(n_estimators=200).fit(X_train, y_train)

    gini_baseline = credit_metrics(y_test, baseline.predict_proba(X_test)[:, 1])["gini"]
    gini_lgbm = credit_metrics(y_test, lgbm.predict_proba(X_test)[:, 1])["gini"]
    assert gini_lgbm >= gini_baseline - 0.02
    assert gini_lgbm > 0.4
