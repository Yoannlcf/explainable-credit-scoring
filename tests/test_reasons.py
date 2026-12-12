"""Tests for the per-client reason codes."""

import pytest

from src import features, reasons, train_lgbm
from tests.test_lgbm import make_step_dataset


@pytest.mark.parametrize(
    ("feature", "value", "text"),
    [
        ("pay_1", 2, "2 months late in September"),
        ("pay_3", 1, "1 month late in July"),
        ("pay_6", -2, "no payment delay in April"),
        ("pay_amt2", 1500, "paid NT$1,500 in August"),
        ("bill_amt1", 32000, "bill of NT$32,000 in September"),
        ("limit_bal", 50000, "credit limit of NT$50,000"),
        ("age", 35, "age 35"),
    ],
)
def test_describe(feature, value, text):
    assert reasons.describe(feature, value) == text


@pytest.fixture(scope="module")
def model_and_clients():
    df = make_step_dataset(3_000)
    X_train, X_test, y_train, _ = features.split_train_test(df)
    model = train_lgbm.build_model(n_estimators=100).fit(X_train, y_train)
    return model, X_test


def test_late_client_is_refused_because_of_pay_1(model_and_clients):
    model, X = model_and_clients
    late_client = X[X["pay_1"] == 2].head(1)

    result = reasons.explain_client(model, late_client)

    assert result["decision"] == "refuse"
    assert result["risk_up"][0]["feature"] == "pay_1"
    assert result["risk_up"][0]["text"] == "2 months late in September"


def test_probability_matches_the_model(model_and_clients):
    model, X = model_and_clients
    client = X.head(1)

    result = reasons.explain_client(model, client)

    assert result["probability_of_default"] == pytest.approx(model.predict_proba(client)[0, 1], abs=1e-4)


def test_reasons_are_sorted_and_signed(model_and_clients):
    model, X = model_and_clients

    result = reasons.explain_client(model, X.head(1), n_reasons=3)

    up = [r["contribution"] for r in result["risk_up"]]
    down = [r["contribution"] for r in result["risk_down"]]
    assert len(up) <= 3 and len(down) <= 3
    assert all(c > 0 for c in up) and up == sorted(up, reverse=True)
    assert all(c < 0 for c in down) and down == sorted(down)
