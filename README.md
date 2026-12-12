# Explainable Credit Scoring

![Tests](https://github.com/Yoannlcf/explainable-credit-scoring/actions/workflows/tests.yml/badge.svg)

Predict whether a credit card client will **default next month**, and explain **why** for every decision.

> Status: 🚧 work in progress (V1: explainability)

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
| **LightGBM** | **0.781** | **0.563** | **0.433** | **0.135** |

LightGBM was tuned with 5-fold cross-validation on the training set only (mean validation AUC 0.786 ± 0.007,
early stopping at about 220 trees); the test set was used once, at the end.
`pay_1` and `pay_2` alone account for 59% of its total gain.

**Calibration.** The baseline ranks clients reasonably well but its probabilities are off:
it overestimates the risk of mid-range clients (predicted ~21%, observed ~12%) and underestimates
the riskiest decile (predicted 59%, observed 67%), because it treats `pay_1` as linear while the real risk
jumps once a client is one month late. LightGBM captures that jump: every decile is within 3.4 points
of the observed default rate.

![Calibration of both models](docs/calibration.png)

**Decision threshold.** Assuming that lending to a defaulter costs 5 times more than refusing a good
client, each model's cost-minimising threshold is chosen on 5-fold out-of-fold predictions of the training set
(never on the test set):

| Model | Threshold | Approval rate | Default rate of accepted | Defaulters caught | Cost per client |
|---|---|---|---|---|---|
| Logistic regression | 0.24 | 69.4% | 13.6% | 57.2% | 0.653 |
| LightGBM | 0.18 | 61.9% | 10.9% | 69.4% | 0.566 |

## Explainability (SHAP)

SHAP splits every prediction into one contribution per feature: base value + contributions = model output.
Averaged over the 6,000 test clients (`python -m src.explain`):

1. **`pay_1` (September repayment status) dominates**, twice as important as any other feature
   (mean |SHAP| 0.42 log-odds). Being on time (-2, -1 or 0) lowers the risk by the same amount (about -0.3),
   one month late adds +0.16, and **two months late adds +1.7**: the model learned a jump, not a straight line.
2. **The credit limit comes second** (0.21): a high limit lowers the predicted risk, a low limit raises it.
3. **Payment amounts matter more than bill amounts**: clients who paid more in previous months are safer.
4. **Demographics barely count**: age, education and marriage are at the bottom of the ranking (about 0.03 each).

![SHAP summary](docs/shap_summary.png)
![Effect of pay_1](docs/shap_dependence_pay_1.png)

## Getting started

```bash
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1   |   macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
# macOS only, needed by LightGBM: brew install libomp

python -m src.download_data   # downloads the data into data/raw/
python -m src.explore         # prints a first overview of the dataset
python -m src.clean           # quality checks + cleaned data in data/processed/
python -m src.analyze         # default rate by segment (SQL on Parquet with DuckDB)
python -m src.train_baseline  # logistic regression baseline: AUC, Gini, KS on a held-out test set
python -m src.train_lgbm      # LightGBM: 5-fold cross-validation, then comparison with the baseline
python -m src.evaluate        # calibration (Brier score, reliability curves) and decision thresholds
python -m src.explain         # SHAP: global importance and effect of each feature
```

## Experiment tracking (MLflow)

Every training run is recorded in MLflow (local SQLite database `mlflow.db`): parameters,
metrics (AUC, Gini, KS, Brier, cross-validation AUC per fold), feature importance,
calibration figure and the trained model with its input signature.

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db   # then open http://127.0.0.1:5000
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
- [x] Gradient boosting (LightGBM) with cross-validation
- [x] Experiment tracking with MLflow
- [x] Explainability with SHAP: global importance and feature effects
- [ ] Explainability per client: reason codes
- [ ] REST API with FastAPI (`/predict` returns probability and reasons)
- [ ] Docker

**V2**
- [ ] MLflow model registry, API loads the production model
- [ ] Fairness analysis (sex, age)
- [ ] Drift monitoring (Population Stability Index)
- [ ] Online deployment and a small client-facing demo
