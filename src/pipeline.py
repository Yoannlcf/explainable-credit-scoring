"""Run the whole project, from raw data to explanations, with one command.

Run from the project root:
    python -m src.pipeline                   # everything, including the download
    python -m src.pipeline --skip-download   # reuse data/raw if it is already there
"""

import argparse
import time

from src import (
    clean,
    download_data,
    drift,
    evaluate,
    explain,
    fairness,
    reasons,
    registry,
    train_baseline,
    train_lgbm,
)

STEPS = [
    ("Download the raw data", download_data.main),
    ("Clean the data and run quality checks", clean.main),
    ("Train the baseline (logistic regression)", train_baseline.main),
    ("Train LightGBM", train_lgbm.main),
    ("Register the model, promote it if it beats the champion", registry.main),
    ("Evaluate calibration and decision thresholds", evaluate.main),
    ("Explain the model globally (SHAP)", explain.main),
    ("Explain individual clients (reason codes)", reasons.main),
    ("Audit fairness by sex and age", fairness.main),
    ("Monitor drift (Population Stability Index)", drift.main),
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--skip-download", action="store_true", help="reuse the data already in data/raw")
    args = parser.parse_args()

    start = time.perf_counter()
    for number, (title, step) in enumerate(STEPS, start=1):
        if args.skip_download and step is download_data.main:
            print(f"\n[{number}/{len(STEPS)}] {title}: skipped")
            continue
        print(f"\n[{number}/{len(STEPS)}] {title}\n" + "-" * 60)
        step()
    print(f"\nPipeline finished in {time.perf_counter() - start:.0f} s.")


if __name__ == "__main__":
    main()
