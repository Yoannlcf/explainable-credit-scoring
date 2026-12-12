"""Tests for calibration and decision threshold."""

import numpy as np
import pytest

from src import calibration, threshold


def test_brier_score_is_0_for_perfect_predictions():
    assert calibration.brier_score([0, 1, 0, 1], [0.0, 1.0, 0.0, 1.0]) == 0.0


def test_brier_score_of_a_constant_guess():
    # always 0.5 -> every squared error is 0.25
    assert calibration.brier_score([0, 1, 0, 1], [0.5] * 4) == 0.25


def test_calibration_table_of_a_well_calibrated_model():
    rng = np.random.default_rng(0)
    proba = rng.random(50_000)
    y = (rng.random(50_000) < proba).astype(int)  # defaults happen exactly with probability proba

    table = calibration.calibration_table(y, proba, n_bins=5)

    assert len(table) == 5
    assert table["clients"].sum() == 50_000
    assert (table["gap"].abs() < 0.02).all()


def test_decision_summary_counts():
    y = [0, 0, 1, 1]
    proba = [0.1, 0.6, 0.4, 0.9]  # at 0.5: refuse clients 2 and 4

    summary = threshold.decision_summary(y, proba, 0.5)

    assert summary["approval_rate"] == 0.5
    assert summary["default_rate_of_accepted"] == 0.5   # client 3 accepted and defaults
    assert summary["defaulters_caught"] == 0.5
    # 1 false negative (cost 5) + 1 false positive (cost 1), over 4 clients
    assert summary["cost_per_client"] == pytest.approx(6 / 4)


def test_expensive_misses_push_the_threshold_down():
    rng = np.random.default_rng(1)
    proba = rng.random(5_000)
    y = (rng.random(5_000) < proba).astype(int)

    # Perfectly calibrated scores: theory says refuse when PD > 1 / (1 + 5) = 0.17
    best = threshold.best_threshold(y, proba)

    assert best < 0.5
    assert best == pytest.approx(1 / 6, abs=0.05)
