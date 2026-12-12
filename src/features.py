"""Which columns the model uses, and how the data is split into train and test sets."""

import pandas as pd
from sklearn.model_selection import train_test_split

TARGET = "default"

# Every feature describes the client's credit and repayment behaviour, plus age.
FEATURES = (
    ["limit_bal", "age"]
    + [f"pay_{i}" for i in range(1, 7)]       # repayment status: -2 to 8 (months late)
    + [f"bill_amt{i}" for i in range(1, 7)]   # bill statement amounts
    + [f"pay_amt{i}" for i in range(1, 7)]    # amounts actually paid
)

# Never given to the model:
# - "id" is just a row number, it carries no information about the client;
# - "sex" and "marriage" are protected attributes: refusing credit because of gender or family
#   situation is discrimination (in France: Code penal, art. 225-1);
# - "education" judges a client on his group rather than on his own behaviour, and its
#   "others" category (468 clients) gave large, unstable effects. Removing both costs only
#   0.003 of Gini on the test set.
# They stay in the data only to audit the model's fairness later. Age stays in the model
# for now and will be audited too.
EXCLUDED = ["id", "sex", "marriage", "education"]

TEST_SIZE = 0.2      # 20% of clients are hidden from training and used only for evaluation
RANDOM_STATE = 42    # fixed seed: the same split every time, so results are reproducible


def split_train_test(df: pd.DataFrame):
    """Return X_train, X_test, y_train, y_test.

    stratify=y keeps the same default rate (22%) in both sets.
    """
    X = df[FEATURES]
    y = df[TARGET]
    return train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y)
