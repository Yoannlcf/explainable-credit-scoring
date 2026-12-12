# Explainable Credit Scoring

![Tests](https://github.com/Yoannlcf/explainable-credit-scoring/actions/workflows/tests.yml/badge.svg)

Predict whether a credit card client will **default next month**, and explain **why** for every decision.

> Status: 🚧 work in progress (V1: calibration and decision threshold)

## Dataset

[Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)
(UCI Machine Learning Repository, Yeh 2009, CC BY 4.0): 30,000 credit card clients in Taiwan,
April to September 2005. 23 features (credit limit, demographics, 6 months of repayment status,
bill amounts and payments) and a binary target `default`.

## Key findings (exploratory analysis)

Default rate over the whole dataset: **22.1%** (6,636 of 30,000 clients). Figures from `python -m src.analyze`.

1. **Recent repayment behaviour is by far the strongest signal.** Clients who paid on time in September 2005 default in **13.8%** of cases, against **33.9%** one month late and **69.1%** two months late: 5 times more.
2. **Late payments that repeat are worse.** Clients never late over the 6 months default in **11.7%** of cases; clients late every month in **70.3%**.
3. **The credit limit already carries the bank's risk view.** The lowest credit-limit quintile (NT$10k-50k) defaults at **33.4%**, the highest (NT$270k-1M) at **13.8%**.
4. **Demographics matter much less** (age bands 20.3% to 25.3%, education 19.2% to 25.2%). Men default more than women (24.2% vs 20.8%), but sex is a protected attribute: it is **not used as a model feature** and is kept only to audit fairness.

## Model results (test set, 6,000 clients)

| Model | AUC | Gini | KS | Brier |
|---|---|---|---|---|
| Logistic regression (baseline) | 0.709 | 0.418 | 0.370 | 0.147 |

**Calibration.** The baseline ranks clients reasonably well but its probabilities are off:
it overestimates the risk of mid-range clients (predicted ~21%, observed ~12%) and underestimates
the riskiest decile (predicted 59%, observed 67%). The cause is the linear effect of `pay_1`,
while the real risk jumps only once a client is at least one month late.

![Calibration of the baseline](docs/calibration_baseline.png)

**Decision threshold.** Assuming that lending to a defaulter costs 5 times more than refusing a good
client, the cost-minimising threshold (chosen with 5-fold out-of-fold predictions on the training set,
never on the test set) is **0.24**, not 0.5. On the test set it catches **57%** of defaulters instead of 24%,
for an approval rate of 69%, and lowers the cost per client from 0.86 to 0.65.

## Getting started

```bash
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1   |   macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt

python -m src.download_data   # downloads the data into data/raw/
python -m src.explore         # prints a first overview of the dataset
python -m src.clean           # quality checks + cleaned data in data/processed/
python -m src.analyze         # default rate by segment (SQL on Parquet with DuckDB)
python -m src.train_baseline  # logistic regression baseline: AUC, Gini, KS on a held-out test set
python -m src.evaluate_baseline  # calibration (Brier score, reliability curve) and decision threshold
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
- [x] Baseline model: logistic regression (ROC-AUC, Gini, KS)
- [x] Calibration (reliability curve, Brier score) and business decision threshold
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
