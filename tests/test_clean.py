"""Tests for src/clean.py and src/analyze.py, on small hand-made DataFrames."""

import pandas as pd
import pytest

from src import analyze, clean


def make_clients(n: int = 3, **overrides) -> pd.DataFrame:
    """Build n valid clients; keyword arguments replace whole columns."""
    data = {
        "id": list(range(1, n + 1)),
        "limit_bal": [50_000] * n,
        "sex": [1] * n,
        "education": [2] * n,
        "marriage": [1] * n,
        "age": [30] * n,
        **{f"pay_{i}": [0] * n for i in range(1, 7)},
        **{f"bill_amt{i}": [1_000] * n for i in range(1, 7)},
        **{f"pay_amt{i}": [500] * n for i in range(1, 7)},
        "default": [0] * n,
    }
    data.update(overrides)
    return pd.DataFrame(data)


def test_unknown_education_codes_become_others():
    df = make_clients(5, education=[0, 1, 4, 5, 6])

    cleaned = clean.regroup_unknown_codes(df)

    assert cleaned["education"].tolist() == [4, 1, 4, 4, 4]


def test_unknown_marriage_code_becomes_others():
    df = make_clients(4, marriage=[0, 1, 2, 3])

    cleaned = clean.regroup_unknown_codes(df)

    assert cleaned["marriage"].tolist() == [3, 1, 2, 3]


def test_regroup_does_not_modify_the_input():
    df = make_clients(2, education=[0, 5])

    clean.regroup_unknown_codes(df)

    assert df["education"].tolist() == [0, 5]


def test_valid_data_passes_every_check():
    results = clean.run_quality_checks(make_clients())

    assert all(failures == 0 for failures in results.values())


@pytest.mark.parametrize(
    ("column", "bad_values", "check_name"),
    [
        ("id", [1, 1, 2], "id_is_unique"),
        ("default", [0, 1, 2], "target_is_0_or_1"),
        ("limit_bal", [0, 10_000, 20_000], "credit_limit_is_positive"),
        ("age", [17, 30, 40], "age_between_18_and_100"),
        ("sex", [1, 2, 3], "sex_is_1_or_2"),
        ("education", [1, 2, 6], "education_is_documented"),
        ("marriage", [0, 1, 2], "marriage_is_documented"),
        ("pay_3", [-3, 0, 1], "pay_status_between_-2_and_9"),
        ("pay_amt2", [-1, 0, 100], "payments_are_not_negative"),
        ("bill_amt1", [None, 1.0, 2.0], "no_missing_values"),
    ],
)
def test_each_check_catches_one_broken_row(column, bad_values, check_name):
    df = make_clients(3, **{column: bad_values})

    results = clean.run_quality_checks(df)

    assert results[check_name] == 1


def test_default_rate_by_pay_1(tmp_path):
    # 2 clients on time (no default), 2 clients two months late (one default)
    df = make_clients(4, pay_1=[0, -1, 2, 2], default=[0, 0, 1, 0])
    path = tmp_path / "clean.parquet"
    df.to_parquet(path, index=False)

    rows = analyze.default_rate_by_segment(
        analyze.QUERIES["Repayment status in September 2005 (pay_1)"], str(path)
    )

    assert rows == [("0. paid on time", 2, 0.0), ("2. two months late", 2, 50.0)]
