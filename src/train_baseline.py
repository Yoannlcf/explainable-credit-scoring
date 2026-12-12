"""Train the baseline model: a logistic regression.

A baseline is a simple, well-understood model. Every more complex model (LightGBM later)
must beat it, otherwise its extra complexity is not worth it.

Run from the project root (after src.clean):
    python -m src.train_baseline
"""

from pathlib import Path

import joblib
import mlflow
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.clean import CLEAN_PATH
from src.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, split_train_test
from src.calibration import brier_score
from src.metrics import credit_metrics
from src.tracking import log_model, start_run

MODEL_PATH = Path("models") / "baseline_logreg.joblib"


def build_model() -> Pipeline:
    """Preprocessing + logistic regression, chained in a single scikit-learn Pipeline.

    - StandardScaler puts every numeric column on the same scale (mean 0, std 1),
      otherwise bill amounts (up to 1,000,000) would crush pay status (-2 to 8).
    - OneHotEncoder turns education = 2 into education_2 = 1 and the others = 0.
      drop="first" removes the first category (the reference): its effect is already in
      the intercept, and keeping it would make the coefficients hard to read.
    The Pipeline learns the scaling on the training set only, then reuses it on the test set.
    """
    preprocessing = ColumnTransformer(
        [
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
            ("categorical", OneHotEncoder(drop="first", handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )
    return Pipeline(
        [
            ("preprocessing", preprocessing),
            ("model", LogisticRegression(max_iter=1000)),
        ]
    )


def top_coefficients(model: Pipeline, n: int = 8) -> pd.Series:
    """The n features with the largest effect (in absolute value) on the default probability.

    Positive = increases the risk, negative = decreases it (for +1 standard deviation).
    """
    names = model.named_steps["preprocessing"].get_feature_names_out()
    coefs = pd.Series(model.named_steps["model"].coef_[0], index=names)
    return coefs.reindex(coefs.abs().sort_values(ascending=False).index).head(n)


def main() -> None:
    df = pd.read_parquet(CLEAN_PATH)
    X_train, X_test, y_train, y_test = split_train_test(df)
    print(f"Train: {len(X_train):,} clients ({y_train.mean():.1%} defaults)")
    print(f"Test:  {len(X_test):,} clients ({y_test.mean():.1%} defaults)\n")

    # Everything inside this "with" block is recorded in one MLflow run.
    with start_run("logistic_regression"):
        model = build_model()
        model.fit(X_train, y_train)
        mlflow.log_params({
            "model_type": "logistic_regression",
            "n_features": X_train.shape[1],
            # regularisation strength (scikit-learn >= 1.10 uses alpha; C is deprecated)
            "alpha": model.named_steps["model"].alpha,
        })

        # predict_proba returns 2 columns: P(no default), P(default). We keep the second one.
        proba_train = model.predict_proba(X_train)[:, 1]
        proba_test = model.predict_proba(X_test)[:, 1]

        print(f"{'set':<8}{'AUC':>8}{'Gini':>8}{'KS':>8}")
        for name, y, proba in [("train", y_train, proba_train), ("test", y_test, proba_test)]:
            m = credit_metrics(y, proba)
            print(f"{name:<8}{m['auc']:>8.4f}{m['gini']:>8.4f}{m['ks']:>8.4f}")
            mlflow.log_metrics({f"{name}_{key}": value for key, value in m.items()})  # train_auc...
        mlflow.log_metric("test_brier", brier_score(y_test, proba_test))

        accuracy = (model.predict(X_test) == y_test).mean()
        always_no_default = (y_test == 0).mean()
        print(f"\nAccuracy on test:                    {accuracy:.1%}")
        print(f"Accuracy of 'nobody ever defaults':  {always_no_default:.1%}  <- why accuracy is misleading")

        print("\nLargest coefficients (positive = riskier):")
        print(top_coefficients(model).round(3).to_string())

        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, MODEL_PATH)
        log_model(model, X_train)
        print(f"\nModel saved to {MODEL_PATH} and logged to MLflow")


if __name__ == "__main__":
    main()
