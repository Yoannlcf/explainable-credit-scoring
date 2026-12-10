"""Download the UCI "Default of Credit Card Clients" dataset and save it as Parquet.

Source: Yeh, I. (2009). UCI Machine Learning Repository, CC BY 4.0.
https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients

Run from the project root:
    python -m src.download_data
"""

import io
import zipfile
from pathlib import Path

import pandas as pd
import requests

URL = "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"
DATA_DIR = Path("data")
RAW_PATH = DATA_DIR / "raw" / "credit_default.parquet"


def download_excel(url: str = URL) -> bytes:
    """Download the zip archive and return the bytes of the .xls file inside it."""
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        xls_names = [name for name in archive.namelist() if name.endswith(".xls")]
        if not xls_names:
            raise ValueError(f"No .xls file found in the archive: {archive.namelist()}")
        return archive.read(xls_names[0])


def clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Give the columns consistent, lowercase names.

    - The original file names the first repayment status PAY_0, then PAY_2..PAY_6.
      We rename it PAY_1 so that it matches BILL_AMT1 and PAY_AMT1 (September 2005).
    - The long target name becomes simply "default".
    """
    df = df.rename(columns={"PAY_0": "PAY_1", "default payment next month": "default"})
    df.columns = [col.lower() for col in df.columns]
    return df


def main() -> None:
    print(f"Downloading {URL} ...")
    xls_bytes = download_excel()

    # Row 0 of the sheet holds codes (X1, X2, ...); the real column names are on row 1.
    df = pd.read_excel(io.BytesIO(xls_bytes), header=1, engine="calamine")
    df = clean_columns(df)

    RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(RAW_PATH, index=False)
    print(f"Saved {len(df):,} rows x {df.shape[1]} columns to {RAW_PATH}")


if __name__ == "__main__":
    main()
