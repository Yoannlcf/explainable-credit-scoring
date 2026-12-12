"""Train a gradient boosting model (LightGBM) and compare it with the baseline.

Gradient boosting builds hundreds of small decision trees, one after the other:
each new tree corrects the errors of the previous ones. Trees capture what the
logistic regression cannot: thresholds ("risk jumps once a client is 1 month late")
and interactions between features.

Run from the project root (after src.train_baseline):
    python -m src.train_lgbm
"""

from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, early_stopping
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from src.calibration import brier_score
from src.clean import CLEAN_PATH
from src.features import RANDOM_STATE, split_train_test
from src.metrics import credit_metrics
from src.tracking import log_model, start_run
from src.train_baseline import MODEL_PATH as BASELINE_PATH

MODEL_PATH = Path("models") / "lgbm.joblib"

# Hyperparameters: settings chosen by us, not learned from the data.
PARAMS = {
    "learning_rate": 0.03,     # small steps: each tree corrects only a little -> more stable
    "num_leaves": 15,          # small trees (at most 15 final groups of clients each)
    "min_child_samples": 100,  # a leaf needs at least 100 clients: avoids learning noise
    "subsample": 0.8,          # each tree sees a random 80% of the clients...
    "subsample_freq": 1,
    "colsample_bytree": 0.8,   # ...and a random 80% of the features
    "reg_lambda": 1.0,         # penalty on extreme leaf values
    "random_state": RANDOM_STATE,
    "verbose": -1,
}
MAX_TREES = 2000

# LightGBM classes that MLflow may load back from a saved model (see src/tracking.py).
TRUSTED_TYPES = ["collections.OrderedDict", "lightgbm.basic.Booster", "lightgbm.sklearn.LGBMClassifier"]


def build_model(n_estimators: int = MAX_TREES) -> LGBMClassifier:
    return LGBMClassifier(n_estimators=n_estimators, **PARAMS)


def cross_validate(X: pd.DataFrame, y: pd.Series, n_splits: int = 5) -> pd.DataFrame:
    """5-fold cross-validation on the TRAINING set only.

    For each fold: train on 4/5 of the clients, validate on the remaining 1/5.
    Early stopping: we keep adding trees while the validation AUC improves,
    and stop after 100 trees without progress. This tells us how many trees to use.
    """
    folds = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    rows = []
    for fold, (fit_idx, val_idx) in enumerate(folds.split(X, y), start=1):
        model = build_model()
        model.fit(
            X.iloc[fit_idx], y.iloc[fit_idx],
            eval_X=X.iloc[val_idx],
            eval_y=y.iloc[val_idx],
            eval_metric="auc",
            callbacks=[early_stopping(stopping_rounds=100, verbose=False)],
        )
        proba = model.predict_proba(X.iloc[val_idx])[:, 1]
        rows.append({
            "fold": fold,
            "best_n_trees": model.best_iteration_,
            "val_auc": round(roc_auc_score(y.iloc[val_idx], proba), 4),
        })
    return pd.DataFrame(rows)


def main() -> None:
    df = pd.read_parquet(CLEAN_PATH)
    X_train, X_test, y_train, y_test = split_train_test(df)

    with start_run("lightgbm"):
        mlflow.log_params({"model_type": "lightgbm", "n_features": X_train.shape[1], **PARAMS})

        print("5-fold cross-validation on the training set:")
        cv = cross_validate(X_train, y_train)
        print(cv.to_string(index=False))
        n_trees = int(np.mean(cv["best_n_trees"]))
        print(f"Mean validation AUC: {cv['val_auc'].mean():.4f} (+/- {cv['val_auc'].std():.4f})")
        print(f"Number of trees kept: {n_trees}\n")
        for row in cv.itertuples():
            mlflow.log_metric("cv_fold_auc", row.val_auc, step=row.fold)  # one point per fold
        mlflow.log_metrics({"cv_auc_mean": cv["val_auc"].mean(), "cv_auc_std": cv["val_auc"].std()})
        mlflow.log_param("n_estimators", n_trees)

        # Final model: all the training clients, with the number of trees found above.
        model = build_model(n_estimators=n_trees).fit(X_train, y_train)
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, MODEL_PATH)
        log_model(model, X_train, trusted_types=TRUSTED_TYPES)

        # First look at the test set, once, at the very end.
        baseline = joblib.load(BASELINE_PATH)
        rows = []
        for name, m in [("logistic regression", baseline), ("LightGBM", model)]:
            proba = m.predict_proba(X_test)[:, 1]
            rows.append({"model": name, **credit_metrics(y_test, proba), "brier": brier_score(y_test, proba)})
        print("Test set (6,000 clients never seen during training):")
        print(pd.DataFrame(rows).to_string(index=False))
        lgbm_results = rows[-1]
        mlflow.log_metrics({f"test_{key}": lgbm_results[key] for key in ("auc", "gini", "ks", "brier")})

        importance = pd.Series(model.booster_.feature_importance("gain"), index=X_train.columns)
        importance = (importance / importance.sum()).sort_values(ascending=False)
        print("\nMost useful features (share of total gain):")
        print(importance.head(8).round(3).to_string())
        mlflow.log_dict(importance.round(4).to_dict(), "feature_importance.json")  # a file in the run

        print(f"\nModel saved to {MODEL_PATH} and logged to MLflow")


if __name__ == "__main__":
    main()
