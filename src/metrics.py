"""Metrics used in credit scoring to judge how well a model ranks clients by risk."""

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def gini_from_auc(auc: float) -> float:
    """Gini = 2 * AUC - 1. Banks usually report Gini rather than AUC.

    0 = random ranking, 1 = perfect ranking.
    """
    return 2 * auc - 1


def ks_statistic(y_true, y_proba) -> float:
    """Kolmogorov-Smirnov: the largest gap between the share of defaulters and the share
    of non-defaulters caught when we refuse the riskiest clients first. Between 0 and 1.
    """
    false_positive_rate, true_positive_rate, _ = roc_curve(y_true, y_proba)
    return float(np.max(true_positive_rate - false_positive_rate))


def credit_metrics(y_true, y_proba) -> dict[str, float]:
    """AUC, Gini and KS for predicted default probabilities."""
    auc = float(roc_auc_score(y_true, y_proba))
    return {
        "auc": round(auc, 4),
        "gini": round(gini_from_auc(auc), 4),
        "ks": round(ks_statistic(y_true, y_proba), 4),
    }
