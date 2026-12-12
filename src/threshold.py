"""Turn a probability into a decision: above the threshold, the loan is refused.

The best threshold is NOT 0.5. It depends on what each mistake costs the bank:
- a false negative (we lend to a client who defaults) loses a large part of the loan;
- a false positive (we refuse a client who would have paid) loses only the margin.
"""

import numpy as np

# Illustrative assumption: lending to a defaulter costs 5 times more than refusing a good client.
# In a real bank these costs come from the finance team (LGD, interest margin...).
COST_FALSE_NEGATIVE = 5.0
COST_FALSE_POSITIVE = 1.0


def decision_summary(y_true, y_proba, threshold: float) -> dict[str, float]:
    """What happens if we refuse every client whose PD is >= threshold."""
    y_true = np.asarray(y_true)
    refused = np.asarray(y_proba) >= threshold
    false_negatives = int(((~refused) & (y_true == 1)).sum())   # defaulters we accepted
    false_positives = int((refused & (y_true == 0)).sum())      # good clients we refused
    accepted = ~refused
    return {
        "threshold": round(threshold, 2),
        "approval_rate": round(float(accepted.mean()), 3),
        "default_rate_of_accepted": round(float(y_true[accepted].mean()) if accepted.any() else 0.0, 3),
        "defaulters_caught": round(float(refused[y_true == 1].mean()), 3),  # recall
        "cost_per_client": round(
            (COST_FALSE_NEGATIVE * false_negatives + COST_FALSE_POSITIVE * false_positives) / len(y_true), 4
        ),
    }


def best_threshold(y_true, y_proba, candidates=None) -> float:
    """The threshold, among the candidates, with the lowest total cost."""
    if candidates is None:
        candidates = np.round(np.arange(0.05, 0.96, 0.01), 2)
    costs = [decision_summary(y_true, y_proba, t)["cost_per_client"] for t in candidates]
    return float(candidates[int(np.argmin(costs))])
