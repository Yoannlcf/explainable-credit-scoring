"""Tests for drift monitoring (Population Stability Index)."""

import numpy as np
import pandas as pd
import pytest

from src.drift import bin_edges, drift_report, psi, resample, status


def test_psi_is_zero_for_identical_populations():
    values = pd.Series(np.random.default_rng(0).normal(size=5_000))
    assert psi(values, values) == pytest.approx(0.0)


def test_psi_grows_with_the_shift():
    rng = np.random.default_rng(0)
    reference = pd.Series(rng.normal(0, 1, 10_000))
    small = psi(reference, pd.Series(rng.normal(0.1, 1, 10_000)))
    large = psi(reference, pd.Series(rng.normal(1.0, 1, 10_000)))
    assert small < 0.10 < 0.25 < large


def test_few_distinct_values_get_one_bin_each():
    edges = bin_edges(pd.Series([-2, -1, 0, 0, 1, 2, 8]))
    counts, _ = np.histogram([-2, -1, 0, 1, 2, 8], bins=edges)
    assert len(edges) - 1 == 6  # 6 distinct values, 6 bins
    assert list(counts) == [1, 1, 1, 1, 1, 1]


def test_values_never_seen_in_the_reference_still_fall_in_a_bin():
    reference = pd.Series(np.arange(100))
    current = pd.Series([-1_000, 50, 1_000_000])  # far outside the reference range
    assert np.isfinite(psi(reference, current))


def test_status_follows_the_usual_thresholds():
    assert status(0.05) == "stable"
    assert status(0.10) == "moderate shift"
    assert status(0.24) == "moderate shift"
    assert status(0.25) == "major shift"


def test_drift_report_puts_the_shifted_variable_first():
    rng = np.random.default_rng(1)
    reference = pd.DataFrame({"stable": rng.normal(size=5_000), "moving": rng.normal(size=5_000)})
    current = pd.DataFrame({"stable": rng.normal(size=5_000), "moving": rng.normal(2, 1, 5_000)})

    report = drift_report(reference, current, ["stable", "moving"])

    assert list(report["variable"]) == ["moving", "stable"]
    assert report.loc[0, "status"] == "major shift"
    assert report.loc[1, "status"] == "stable"


def test_resample_is_reproducible_and_follows_the_weights():
    df = pd.DataFrame({"late": [1] * 100 + [0] * 900})
    weights = np.where(df["late"] == 1, 3.0, 1.0)  # late clients 3 times more likely

    first, second = resample(df, weights), resample(df, weights)

    assert first.index.equals(second.index)  # same seed, same sample
    # expected share of late clients: 300 / (300 + 900) = 25%, against 10% originally
    assert first["late"].mean() == pytest.approx(0.25, abs=0.04)
