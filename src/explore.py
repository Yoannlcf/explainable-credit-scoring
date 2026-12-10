"""First look at the raw dataset: size, types, missing values, target balance.

Run from the project root (after src.download_data):
    python -m src.explore
"""

import pandas as pd

from src.download_data import RAW_PATH

CATEGORICAL = ["sex", "education", "marriage"]
PAY_STATUS = [f"pay_{i}" for i in range(1, 7)]


def main() -> None:
    df = pd.read_parquet(RAW_PATH)

    print("=== Shape ===")
    print(f"{df.shape[0]:,} rows, {df.shape[1]} columns\n")

    print("=== Column types ===")
    print(df.dtypes.value_counts().to_string(), "\n")

    print("=== Missing values ===")
    print(f"{int(df.isna().sum().sum())} missing values in total\n")

    print("=== Target: default next month ===")
    counts = df["default"].value_counts().sort_index()
    rates = df["default"].value_counts(normalize=True).sort_index()
    print(pd.DataFrame({"count": counts, "share": rates.round(3)}).to_string(), "\n")

    print("=== Categorical columns (value -> count) ===")
    for col in CATEGORICAL:
        print(f"{col}: {df[col].value_counts().sort_index().to_dict()}")
    print()

    print("=== Repayment status pay_1 (September 2005) ===")
    print(df["pay_1"].value_counts().sort_index().to_dict(), "\n")

    print("=== Default rate by pay_1 ===")
    print(df.groupby("pay_1")["default"].agg(["count", "mean"]).round(3).to_string(), "\n")

    print("=== Numeric summary (credit limit, age, first bill and payment) ===")
    print(df[["limit_bal", "age", "bill_amt1", "pay_amt1"]].describe().round(0).to_string())


if __name__ == "__main__":
    main()
