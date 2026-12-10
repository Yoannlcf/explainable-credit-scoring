"""Clean the raw dataset and run data quality checks.

Input:  data/raw/credit_default.parquet        (from src.download_data)
Output: data/processed/credit_clean.parquet

Run from the project root:
    python -m src.clean
"""

from pathlib import Path

import pandas as pd

from src.download_data import RAW_PATH

CLEAN_PATH = Path("data") / "processed" / "credit_clean.parquet"

# Codes documented by the dataset author (Yeh, 2009).
EDUCATION_OTHER = 4  # 1 = graduate school, 2 = university, 3 = high school, 4 = others
MARRIAGE_OTHER = 3   # 1 = married, 2 = single, 3 = others


def regroup_unknown_codes(df: pd.DataFrame) -> pd.DataFrame:
    """Put undocumented category codes into the documented "others" category.

    education uses 0, 5 and 6 although only 1-4 are documented;
    marriage uses 0 although only 1-3 are documented.
    These are rare (about 1% of rows), so merging them into "others" loses little.
    """
    df = df.copy()  # never modify the caller's DataFrame by surprise
    df.loc[~df["education"].isin([1, 2, 3, 4]), "education"] = EDUCATION_OTHER
    df.loc[~df["marriage"].isin([1, 2, 3]), "marriage"] = MARRIAGE_OTHER
    return df


def run_quality_checks(df: pd.DataFrame) -> dict[str, int]:
    """Count the rows that break each rule. 0 everywhere means the data is valid.

    Same idea as run_checks.py in the ECB project: one rule = one named check.
    """
    pay_status = [f"pay_{i}" for i in range(1, 7)]
    pay_amounts = [f"pay_amt{i}" for i in range(1, 7)]
    return {
        "id_is_unique": int(df["id"].duplicated().sum()),
        "target_is_0_or_1": int((~df["default"].isin([0, 1])).sum()),
        "credit_limit_is_positive": int((df["limit_bal"] <= 0).sum()),
        "age_between_18_and_100": int((~df["age"].between(18, 100)).sum()),
        "sex_is_1_or_2": int((~df["sex"].isin([1, 2])).sum()),
        "education_is_documented": int((~df["education"].isin([1, 2, 3, 4])).sum()),
        "marriage_is_documented": int((~df["marriage"].isin([1, 2, 3])).sum()),
        "pay_status_between_-2_and_9": int((~df[pay_status].isin(range(-2, 10))).any(axis=1).sum()),
        "payments_are_not_negative": int((df[pay_amounts] < 0).any(axis=1).sum()),
        "no_missing_values": int(df.isna().any(axis=1).sum()),
    }


def main() -> None:
    raw = pd.read_parquet(RAW_PATH)
    print("Quality checks on the RAW data (rows breaking each rule):")
    for name, failures in run_quality_checks(raw).items():
        print(f"  {'PASS' if failures == 0 else 'FAIL'}  {name:<30} {failures}")

    clean = regroup_unknown_codes(raw)
    results = run_quality_checks(clean)
    print("\nQuality checks on the CLEAN data:")
    for name, failures in results.items():
        print(f"  {'PASS' if failures == 0 else 'FAIL'}  {name:<30} {failures}")

    if any(results.values()):
        raise SystemExit("Some checks failed: the clean file was NOT written.")

    CLEAN_PATH.parent.mkdir(parents=True, exist_ok=True)
    clean.to_parquet(CLEAN_PATH, index=False)
    print(f"\nSaved {len(clean):,} rows to {CLEAN_PATH}")


if __name__ == "__main__":
    main()
