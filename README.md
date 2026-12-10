# Explainable Credit Scoring

![Tests](https://github.com/Yoannlcf/explainable-credit-scoring/actions/workflows/tests.yml/badge.svg)

Predict whether a credit card client will **default next month**, and explain **why** for every decision.

> Status: 🚧 work in progress (V1: data cleaning and exploratory analysis)

## Dataset

[Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)
(UCI Machine Learning Repository, Yeh 2009, CC BY 4.0): 30,000 credit card clients in Taiwan,
April to September 2005. 23 features (credit limit, demographics, 6 months of repayment status,
bill amounts and payments) and a binary target `default`.

## Getting started

```bash
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1   |   macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt

python -m src.download_data   # downloads the data into data/raw/
python -m src.explore         # prints a first overview of the dataset
python -m src.clean           # quality checks + cleaned data in data/processed/
python -m src.analyze         # default rate by segment (SQL on Parquet with DuckDB)
```

## Automated tests

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -v
```

The same tests run on GitHub Actions at every push (see the badge above).

## Roadmap

**V1**
- [x] Data download, first exploration, tests and CI from day one
- [x] Cleaning, 10 data quality checks and exploratory analysis
- [ ] Baseline model: logistic regression (ROC-AUC, Gini)
- [ ] Calibration (reliability curve, Brier score) and business decision threshold
- [ ] Gradient boosting (LightGBM) with cross-validation
- [ ] Experiment tracking with MLflow
- [ ] Explainability with SHAP: global and per client (reason codes)
- [ ] REST API with FastAPI (`/predict` returns probability and reasons)
- [ ] Docker

**V2**
- [ ] MLflow model registry, API loads the production model
- [ ] Fairness analysis (sex, age)
- [ ] Drift monitoring (Population Stability Index)
- [ ] Online deployment and a small client-facing demo
