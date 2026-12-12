"""Tests for the features, the credit metrics and the baseline model."""

import numpy as np
import pandas as pd
import pytest

from src import features, metrics, train_baseline


# ---------- metrics ----------

def test_perfect_ranking_gives_gini_1():
    m = metrics.credit_metrics([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
    assert m == {"auc": 1.0, "gini": 1.0, "ks": 1.0}


def test_reversed_ranking_gives_gini_minus_1():
    m = metrics.credit_metrics([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1])
    assert m["auc"] == 0.0
    assert m["gini"] == -1.0


def test_random_scores_give_gini_close_to_0():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 10_000)
    m = metrics.credit_metrics(y, rng.random(10_000))
    assert abs(m["gini"]) < 0.05


# ---------- features and split ----------

def make_dataset(n: int = 1_000, seed: int = 0) -> pd.DataFrame:
    """Synthetic clients where being late (pay_1 > 0) raises the default risk."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({col: rng.integers(0, 50_000, n) for col in features.FEATURES})
    df["age"] = rng.integers(21, 70, n)
    df["pay_1"] = rng.choice([-1, 0, 1, 2], n)
    df["education"] = rng.choice([1, 2, 3, 4], n)
    df["marriage"] = rng.choice([1, 2, 3], n)
    df["id"] = range(n)
    df["sex"] = rng.choice([1, 2], n)
    df["default"] = (rng.random(n) < np.where(df["pay_1"] > 0, 0.6, 0.1)).astype(int)
    return df


def test_protected_and_useless_columns_are_not_features():
    assert "sex" not in features.FEATURES
    assert "marriage" not in features.FEATURES
    assert "education" not in features.FEATURES
    assert "id" not in features.FEATURES
    assert "default" not in features.FEATURES


def test_split_keeps_default_rate_and_separates_clients():
    df = make_dataset()
    X_train, X_test, y_train, y_test = features.split_train_test(df)

    assert len(X_test) == pytest.approx(0.2 * len(df))
    assert y_train.mean() == pytest.approx(y_test.mean(), abs=0.01)
    assert set(X_train.index).isdisjoint(X_test.index)  # no client in both sets


def test_split_is_reproducible():
    df = make_dataset()
    first = features.split_train_test(df)[1].index
    second = features.split_train_test(df)[1].index
    assert first.equals(second)


# ---------- baseline model ----------

def test_baseline_learns_the_signal():
    df = make_dataset(2_000)
    X_train, X_test, y_train, y_test = features.split_train_test(df)

    model = train_baseline.build_model().fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]

    assert ((proba >= 0) & (proba <= 1)).all()
    assert metrics.credit_metrics(y_test, proba)["gini"] > 0.4
    assert train_baseline.top_coefficients(model, n=1).index[0] == "pay_1"
