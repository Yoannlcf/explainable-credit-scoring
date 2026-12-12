"""Tests for the fairness audit."""

import numpy as np
import pandas as pd
import pytest

from src import features, train_lgbm
from src.fairness import age_band, age_effect, disparity, group_report, retrain_without
from tests.test_lgbm import make_step_dataset


def test_age_bands_have_the_right_boundaries():
    bands = age_band(pd.Series([21, 25, 26, 35, 36, 55, 56, 79]))
    assert list(bands) == ["25 and under", "25 and under", "26-35", "26-35",
                           "36-45", "46-55", "56 and over", "56 and over"]


def test_group_report_counts_decisions_per_group():
    # group a: 4 clients, 1 defaulter; 2 refused (the defaulter and one good client)
    # group b: 2 clients, no defaulter; nobody refused
    y = [1, 0, 0, 0, 0, 0]
    proba = [0.9, 0.5, 0.1, 0.1, 0.1, 0.1]
    groups = ["a", "a", "a", "a", "b", "b"]

    report = group_report(y, proba, groups, threshold=0.3).set_index("group")

    assert report.loc["a", "clients"] == 4
    assert report.loc["a", "approval_rate"] == pytest.approx(0.5)
    assert report.loc["a", "good_clients_refused"] == pytest.approx(1 / 3)
    assert report.loc["b", "approval_rate"] == pytest.approx(1.0)
    assert np.isnan(report.loc["b", "auc"])  # no defaulter in b: AUC undefined


def test_calibration_gap_is_zero_when_predictions_match_reality():
    y = [1, 0, 0, 0, 1, 1, 0, 0]
    proba = [0.25] * 4 + [0.5] * 4  # group a: 25% default, group b: 50%
    groups = ["a"] * 4 + ["b"] * 4

    report = group_report(y, proba, groups, threshold=0.3)

    assert report["calibration_gap"].abs().max() == pytest.approx(0.0)


def test_groups_follow_the_age_band_order():
    ages = pd.Series([60, 30, 22, 40])
    report = group_report([0, 1, 0, 1], [0.1, 0.9, 0.1, 0.9], age_band(ages), threshold=0.5)
    assert list(report["group"]) == ["25 and under", "26-35", "36-45", "56 and over"]


def test_disparity_summarises_the_gaps():
    report = pd.DataFrame({
        "approval_rate": [0.5, 0.8],
        "good_clients_refused": [0.4, 0.1],
        "calibration_gap": [0.02, -0.05],
    })
    result = disparity(report)
    assert result["disparate_impact"] == pytest.approx(0.625)
    assert result["refusal_gap"] == pytest.approx(0.3)
    assert result["max_calibration_gap"] == pytest.approx(0.05)


def test_age_effect_and_retraining_without_age():
    df = make_step_dataset(2_000)
    X_train, X_test, y_train, _ = features.split_train_test(df)
    model = train_lgbm.build_model(n_estimators=50).fit(X_train, y_train)

    effect = age_effect(model, X_test)
    assert set(effect.index) <= set(age_band(X_test["age"]).cat.categories)
    assert effect.abs().max() < 0.5  # in the synthetic data, age carries no signal

    without = retrain_without(X_train, y_train, "age")
    assert "age" not in without.feature_name_
