"""Which columns the model uses, and how the data is split into train and test sets."""

import pandas as pd
from sklearn.model_selection import train_test_split

TARGET = "default"

# Categories coded as numbers, but the numbers have no order (2 is not "more" than 1):
# they are one-hot encoded before modelling.
CATEGORICAL_FEATURES = ["education", "marriage"]

NUMERIC_FEATURES = (
    ["limit_bal", "age"]
    + [f"pay_{i}" for i in range(1, 7)]       # repayment status: -2 to 8 (months late)
    + [f"bill_amt{i}" for i in range(1, 7)]   # bill statement amounts
    + [f"pay_amt{i}" for i in range(1, 7)]    # amounts actually paid
)

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Never given to the model:
# - "id" is just a row number, it carries no information about the client;
# - "sex" is a protected attribute (gender discrimination is illegal in credit decisions).
#   It is kept in the data only to audit the model's fairness later.
EXCLUDED = ["id", "sex"]

TEST_SIZE = 0.2      # 20% of clients are hidden from training and used only for evaluation
RANDOM_STATE = 42    # fixed seed: the same split every time, so results are reproducible


def split_train_test(df: pd.DataFrame):
    """Return X_train, X_test, y_train, y_test.

    stratify=y keeps the same default rate (22%) in both sets.
    """
    X = df[FEATURES]
    y = df[TARGET]
    return train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y)
