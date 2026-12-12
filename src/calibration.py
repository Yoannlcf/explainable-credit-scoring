"""Calibration: does a predicted 20% default probability really mean 20% of defaults?

A model can rank clients well (high Gini) and still give wrong probabilities.
Banks need correct probabilities: the PD feeds the expected loss (PD x LGD x EAD),
the price of the loan and the capital the bank must keep.
"""

import pandas as pd
from sklearn.metrics import brier_score_loss


def brier_score(y_true, y_proba) -> float:
    """Mean squared gap between the predicted probability and what happened (0 or 1).

    0 = perfect. Predicting the average default rate (22%) for everybody gives about 0.17.
    """
    return round(float(brier_score_loss(y_true, y_proba)), 4)


def calibration_table(y_true, y_proba, n_bins: int = 10) -> pd.DataFrame:
    """Sort clients by predicted PD, cut them into n_bins groups of equal size (deciles),
    and compare in each group the average predicted PD with the observed default rate.

    For a well calibrated model, the two columns are close.
    """
    df = pd.DataFrame({"y": list(y_true), "proba": list(y_proba)})
    df["bin"] = pd.qcut(df["proba"].rank(method="first"), n_bins, labels=False) + 1
    table = df.groupby("bin").agg(
        clients=("y", "size"),
        predicted_pd=("proba", "mean"),
        observed_rate=("y", "mean"),
    )
    table["gap"] = table["observed_rate"] - table["predicted_pd"]
    return table.round(3)
