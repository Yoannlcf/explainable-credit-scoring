# Explainable Credit Scoring

![Tests](https://github.com/Yoannlcf/explainable-credit-scoring/actions/workflows/tests.yml/badge.svg)

Predict whether a credit card client will **default next month**, and explain **why** for every decision.

**▶ Live demo: [explainable-credit-scoring.onrender.com](https://explainable-credit-scoring.onrender.com)** (free server: the first visit can take a minute to wake it up)

**📄 Technical documentation** (in French, 23 pages): [docs/documentation_fr.pdf](docs/documentation_fr.pdf)

> Status: ✅ V1 and V2 complete (see the roadmap)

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

**Features.** 20 features describing the client's credit and repayment behaviour (credit limit,
6 months of repayment status, bill amounts and payments) plus age. `sex` and `marriage` are protected
attributes (refusing credit because of gender or family situation is discrimination) and `education`
judges clients on their group rather than their own behaviour: all three are kept only to audit fairness.
Removing `marriage` and `education` cost just 0.003 of Gini.

| Model | AUC | Gini | KS | Brier |
|---|---|---|---|---|
| Logistic regression (baseline) | 0.707 | 0.413 | 0.357 | 0.147 |
| **LightGBM** | **0.780** | **0.560** | **0.436** | **0.135** |

LightGBM was tuned with 5-fold cross-validation on the training set only (mean validation AUC 0.786 ± 0.006,
early stopping at about 190 trees); the test set was used once, at the end.
`pay_1` and `pay_2` alone account for 58% of its total gain.

**Calibration.** The baseline ranks clients reasonably well but its probabilities are off:
it overestimates the risk of mid-range clients (predicted 18%, observed 10% in the 5th decile) and underestimates
the riskiest decile (predicted 59%, observed 67%), because it treats `pay_1` as linear while the real risk
jumps once a client is late. LightGBM captures that jump: every decile is within 2.7 points
of the observed default rate.

![Calibration of both models](docs/calibration.png)

**Decision threshold.** Assuming that lending to a defaulter costs 5 times more than refusing a good
client, each model's cost-minimising threshold is chosen on 5-fold out-of-fold predictions of the training set
(never on the test set):

| Model | Threshold | Approval rate | Default rate of accepted | Defaulters caught | Cost per client |
|---|---|---|---|---|---|
| Logistic regression | 0.23 | 66.1% | 13.5% | 59.6% | 0.654 |
| LightGBM | 0.18 | 62.0% | 10.9% | 69.6% | 0.563 |

## Explainability (SHAP)

SHAP splits every prediction into one contribution per feature: base value + contributions = model output.
Averaged over the 6,000 test clients (`python -m src.explain`):

1. **`pay_1` (September repayment status) dominates**, twice as important as any other feature
   (mean |SHAP| 0.42 log-odds). Being on time (-2, -1 or 0) lowers the risk by the same amount (about -0.3),
   one month late adds +0.18, and **two months late adds +1.7**: the model learned a jump, not a straight line.
2. **The credit limit comes second** (0.20): a high limit lowers the predicted risk, a low limit raises it.
3. **Payment amounts matter more than most bill amounts**: clients who paid more in previous months are safer.
4. **Age barely counts** (0.04), and will be audited for fairness in V2.

![SHAP summary](docs/shap_summary.png)
![Effect of pay_1](docs/shap_dependence_pay_1.png)

### Reason codes for each client

For any client, `src/reasons.py` turns the SHAP contributions into the main reasons behind the score,
in plain language (`python -m src.reasons`). Example, the riskiest client of the test set:

```text
Probability of default: 84.2% (average client: 17.9%) -> REFUSE
  Raises the risk:
    +1.35  3 months late in September
    +0.33  2 months late in August
    +0.21  7 months late in April
    +0.20  7 months late in June
  Lowers the risk:
    -0.01  bill of NT$2,400 in April
```

![Waterfall chart of one client](docs/shap_waterfall_client.png)

## Fairness audit

The model never sees `sex`, `marriage` or `education`, and `age` is its only demographic feature.
That does not make it fair by itself: other features can act as proxies. `python -m src.fairness`
checks the decisions group by group on the test set, at the production threshold (0.18).

| Group | Clients | Observed default rate | Mean predicted PD | Approval rate | Good clients refused |
|---|---|---|---|---|---|
| Male | 2,402 | 23.4% | 22.9% | 60.5% | 30.0% |
| Female | 3,598 | 21.3% | 21.7% | 62.9% | 28.5% |
| 25 and under | 767 | 25.6% | 27.5% | 50.7% | 39.6% |
| 26-35 | 2,492 | 19.7% | 20.0% | 66.5% | 25.4% |
| 36-45 | 1,775 | 22.4% | 21.6% | 63.2% | 28.0% |
| 46-55 | 788 | 25.1% | 24.3% | 57.0% | 33.1% |
| 56 and over | 178 | 25.8% | 25.4% | 56.7% | 33.3% |

![Fairness audit](docs/fairness.png)

1. **Sex: no significant gap.** The model is equally well calibrated for men and women (gap ≤ 0.5 point),
   ranks them equally well (AUC 0.78 for both), and the disparate impact ratio is 0.96,
   well above the usual 0.8 warning level (the "four-fifths rule").
2. **Age: young clients are refused more often.** Only 50.7% of clients aged 25 and under are approved,
   against 66.5% for 26-35 (disparate impact 0.76, below 0.8), and 39.6% of the young clients who would
   have repaid are refused. Part of it is real (they default more: 25.6% vs 19.7%), but the model also
   overestimates their risk by 1.9 points.
3. **The gap does not come from the `age` feature itself.** Its SHAP contribution *lowers* the score of
   young clients (-0.04 log-odds) and raises it after 45 (+0.07). The gap comes from features that
   are correlated with age, such as a lower credit limit.
4. **Removing age makes it worse.** Retrained without `age`, the model loses 0.005 of Gini, and the
   disparate impact drops from 0.76 to 0.72 (young clients approved: 47.5%). Age helps the model
   *correct* the proxies. Hiding a sensitive attribute ("fairness through unawareness") is not enough:
   fairness has to be measured.

What a bank would do next: review the threshold or the credit limit policy for young clients
with the risk and compliance teams, rather than changing the model silently.

## Drift monitoring (PSI)

Defaults are only known months after a loan is granted, so a bank cannot wait for them to spot a model going wrong:
it watches the **inputs** every month. The Population Stability Index compares the distribution of each variable
(and of the score itself) with the training set, bin by bin. Usual reading: below 0.10 stable,
0.10 to 0.25 moderate shift (investigate), above 0.25 major shift (review the model).

The dataset has no dates, so `python -m src.drift` compares the training set with the test set, and with test clients
**resampled** to imitate two realistic shifts. Their real outcomes are known, so we can also see what each shift does.

| Population | Score PSI | Variables shifted (PSI ≥ 0.10) | Default rate | Mean predicted PD | Approval rate | AUC |
|---|---|---|---|---|---|---|
| Test set (no drift) | 0.002 | 0 | 22.1% | 22.2% | 62.0% | 0.780 |
| Recession (late payers × 3) | 0.173 | 3: `pay_1` 0.24, `pay_2` 0.14, score | 31.2% | 31.1% | 44.9% | 0.798 |
| Young clients campaign (≤ 30 years, limit ≤ 100k, × 4) | 0.058 | 2: `age` 0.26, `limit_bal` 0.19 | 25.0% | 24.6% | 56.7% | 0.784 |

![PSI by scenario](docs/drift.png)

1. **No false alarm.** Between the training and test sets every PSI is below 0.005: the monitoring stays quiet
   when nothing changes.
2. **Each shift is caught on the right variables.** The recession moves the payment history and the score;
   the campaign moves age (major shift) and the credit limit, while the score barely moves.
3. **Drift in the inputs is not always a broken model.** Here the shifts only change *who* applies, not how
   each type of client behaves, so the model stays calibrated (predicted 31.1% vs observed 31.2% in the recession).
   But the business impact is real: the approval rate falls from 62% to 45%, which the risk team has to know about.
   A change in *behaviour* (same client, more defaults) would not show in the PSI: it needs the real outcomes,
   which is why banks also back-test their models once defaults are known.

## REST API (FastAPI)

The LightGBM model is served by a REST API (`src/api.py`). Inputs are validated by Pydantic
(types and ranges: a wrong request gets a clear `422` error), and every answer comes with its reasons.

```bash
uvicorn src.api:app --reload   # interactive documentation: http://127.0.0.1:8000/docs
```

| Endpoint | Method | Returns |
|---|---|---|
| `/health` | GET | API status, whether the model is loaded, and its name and version in the registry |
| `/predict` | POST | model version, probability of default, decision (threshold 0.18), top reasons raising and lowering the risk |

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{
  "limit_bal": 50000, "age": 35,
  "pay_1": 2, "pay_2": 2, "pay_3": 0, "pay_4": 0, "pay_5": 0, "pay_6": 0,
  "bill_amt1": 46000, "bill_amt2": 45000, "bill_amt3": 44000, "bill_amt4": 30000, "bill_amt5": 29000, "bill_amt6": 28000,
  "pay_amt1": 0, "pay_amt2": 1500, "pay_amt3": 1500, "pay_amt4": 1000, "pay_amt5": 1000, "pay_amt6": 1000}'
```

```json
{
  "model_version": 1,
  "probability_of_default": 0.6575,
  "decision": "refuse",
  "threshold": 0.18,
  "average_client_probability": 0.1786,
  "risk_up": [
    {"feature": "pay_1", "value": 2.0, "contribution": 1.678, "text": "2 months late in September"},
    {"feature": "pay_2", "value": 2.0, "contribution": 0.387, "text": "2 months late in August"},
    {"feature": "limit_bal", "value": 50000.0, "contribution": 0.156, "text": "credit limit of NT$50,000"},
    {"feature": "pay_amt1", "value": 0.0, "contribution": 0.122, "text": "paid NT$0 in September"}
  ],
  "risk_down": ["..."]
}
```

## Docker

The API runs in a Docker image built from `requirements-api.txt` only (no MLflow or DuckDB:
smaller image, smaller attack surface). The image runs as a non-root user and has a health check on `/health`.

```bash
python -m src.pipeline --skip-download   # the image copies the trained model: train first
docker compose up --build                # then open http://127.0.0.1:8000/docs
```

## Online deployment

The API and its demo page are live at **https://explainable-credit-scoring.onrender.com**, deployed on [Render](https://render.com) (free plan) straight from this repository:
`render.yaml` describes the service, Render builds the same `Dockerfile`, and every push to `main` redeploys it.
The production champion (`models/lgbm.joblib` + `models/model_info.json`, 345 KB) is the only model committed to Git,
so the online image always serves the version promoted in the registry.

- `/`: demo page. Load a real client of the test set, change any value, and see the probability, the decision and its reasons.
- `/docs`: interactive API documentation.
- `/health`: status and model version.

The free plan sleeps after 15 minutes without visitors: the first request then takes about a minute.

## Getting started

```bash
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1   |   macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
# macOS only, needed by LightGBM: brew install libomp

python -m src.pipeline        # runs every step below, in order (about 1 minute)

python -m src.download_data   # downloads the data into data/raw/
python -m src.explore         # prints a first overview of the dataset
python -m src.clean           # quality checks + cleaned data in data/processed/
python -m src.analyze         # default rate by segment (SQL on Parquet with DuckDB)
python -m src.train_baseline  # logistic regression baseline: AUC, Gini, KS on a held-out test set
python -m src.train_lgbm      # LightGBM: 5-fold cross-validation, then comparison with the baseline
python -m src.registry        # registers the model, promotes it to "champion" if it beats the current one
python -m src.evaluate        # calibration (Brier score, reliability curves) and decision thresholds
python -m src.explain         # SHAP: global importance and effect of each feature
python -m src.reasons         # SHAP: reason codes for individual clients
python -m src.fairness        # fairness audit by sex and age group
python -m src.drift           # drift monitoring: Population Stability Index on simulated shifts
```

## Experiment tracking (MLflow)

Every training run is recorded in MLflow (local SQLite database `mlflow.db`): parameters,
metrics (AUC, Gini, KS, Brier, cross-validation AUC per fold), feature importance,
calibration figure and the trained model with its input signature.

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db   # then open http://127.0.0.1:5000
```

### Model registry: champion / challenger

`python -m src.registry` adds the latest LightGBM run as a new version of the registered model
`credit-default-lgbm`. The alias **`champion`** marks the version in production. A new version (the challenger)
takes the alias only if:

1. it passes the quality gates on the test set: AUC ≥ 0.75 and Brier score ≤ 0.15;
2. its Gini is strictly higher than the champion's.

Otherwise the champion stays in place, so retraining can never silently degrade production. Each decision is
written on the version itself (tags `promotion` and `promotion_reason`, visible in the *Models* tab of the MLflow UI).

The API does not import MLflow, which keeps its Docker image small: the champion is exported to
`models/lgbm.joblib` with `models/model_info.json` (name, version, run, metrics), and every API answer
says which `model_version` produced it.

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
- [x] Explainability per client: reason codes
- [x] REST API with FastAPI (`/predict` returns probability, decision and reasons)
- [x] Docker image of the API, one-command pipeline

**V2**
- [x] MLflow model registry (champion / challenger with quality gates), the API serves the champion
- [x] Fairness audit (sex, age), with a model retrained without age for comparison
- [x] Drift monitoring (Population Stability Index) on simulated shifts
- [x] Online deployment (Render) and a client-facing demo page
- [x] Technical documentation in French (LaTeX, 23 pages)
