"""Tests for the SHAP explanations."""

import numpy as np

from src import explain, features, train_lgbm
from tests.test_lgbm import make_step_dataset


def trained_model_and_data():
    df = make_step_dataset(2_000)
    X_train, X_test, y_train, _ = features.split_train_test(df)
    model = train_lgbm.build_model(n_estimators=100).fit(X_train, y_train)
    return model, X_test


def test_shap_values_add_up_to_the_model_output():
    # The founding property of SHAP: base value + sum of contributions = model output (log-odds)
    model, X = trained_model_and_data()

    explanation = explain.shap_values(model, X)

    rebuilt = explanation.base_values + explanation.values.sum(axis=1)
    assert np.allclose(rebuilt, model.predict(X, raw_score=True), atol=1e-6)


def test_global_importance_ranks_the_real_signal_first():
    # In the synthetic data, only pay_1 drives the risk
    model, X = trained_model_and_data()

    importance = explain.global_importance(explain.shap_values(model, X))

    assert importance.index[0] == "pay_1"
    assert len(importance) == len(features.FEATURES)
    assert (importance >= 0).all()
