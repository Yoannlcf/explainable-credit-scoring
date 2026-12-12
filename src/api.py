"""REST API: send one client's data, get back the probability of default, the decision and the reasons.

Run from the project root (after src.train_lgbm):
    uvicorn src.api:app --reload
then open http://127.0.0.1:8000 for the demo page, or http://127.0.0.1:8000/docs for the
interactive documentation.
"""

import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
import shap
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from src.features import FEATURES
from src.config import LGBM_MODEL_PATH
from src.reasons import THRESHOLD, explain_client

# The tests point this variable to a small model trained on the fly.
MODEL_FILE = Path(os.environ.get("MODEL_PATH", LGBM_MODEL_PATH))
# Written by src.registry next to the model: which registry version is being served.
MODEL_INFO_FILE = MODEL_FILE.with_name("model_info.json")

# Repayment status: -2 = no consumption, -1 = paid in full, 0 = revolving credit, 1..9 = months late.
PayStatus = Field(ge=-2, le=9)
Amount = Field(ge=0)  # payments cannot be negative


class Client(BaseModel):
    """The 20 features of one client. Pydantic checks types and ranges before the model sees them:
    a wrong request gets a clear 422 error instead of a silent, absurd prediction."""

    limit_bal: float = Field(gt=0, description="Credit limit (NT$)")
    age: int = Field(ge=18, le=100)
    pay_1: int = PayStatus
    pay_2: int = PayStatus
    pay_3: int = PayStatus
    pay_4: int = PayStatus
    pay_5: int = PayStatus
    pay_6: int = PayStatus
    # Bills can be negative: the client paid more than he owed.
    bill_amt1: float
    bill_amt2: float
    bill_amt3: float
    bill_amt4: float
    bill_amt5: float
    bill_amt6: float
    pay_amt1: float = Amount
    pay_amt2: float = Amount
    pay_amt3: float = Amount
    pay_amt4: float = Amount
    pay_amt5: float = Amount
    pay_amt6: float = Amount

    model_config = {
        "json_schema_extra": {
            "examples": [{
                "limit_bal": 50000, "age": 35,
                "pay_1": 2, "pay_2": 2, "pay_3": 0, "pay_4": 0, "pay_5": 0, "pay_6": 0,
                "bill_amt1": 46000, "bill_amt2": 45000, "bill_amt3": 44000,
                "bill_amt4": 30000, "bill_amt5": 29000, "bill_amt6": 28000,
                "pay_amt1": 0, "pay_amt2": 1500, "pay_amt3": 1500,
                "pay_amt4": 1000, "pay_amt5": 1000, "pay_amt6": 1000,
            }]
        }
    }


class Reason(BaseModel):
    feature: str
    value: float
    contribution: float = Field(description="SHAP contribution in log-odds (positive = riskier)")
    text: str


class Prediction(BaseModel):
    model_version: int | None = Field(description="Version of the model in the MLflow registry")
    probability_of_default: float
    decision: Literal["accept", "refuse"]
    threshold: float
    average_client_probability: float
    risk_up: list[Reason]
    risk_down: list[Reason]


class Health(BaseModel):
    status: str
    model_loaded: bool
    model_name: str | None = Field(description="Registered model served by the API")
    model_version: int | None = Field(description="Its version in the MLflow registry (None if never registered)")


# Loading the model and building the SHAP explainer takes time: do it ONCE, when the API starts,
# not at every request. "lifespan" runs the code before "yield" at startup.
resources = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    model = joblib.load(MODEL_FILE)
    resources["model"] = model
    resources["explainer"] = shap.TreeExplainer(model)
    # A model trained but never registered has no info file: version unknown (None).
    resources["info"] = json.loads(MODEL_INFO_FILE.read_text()) if MODEL_INFO_FILE.exists() else {}
    yield
    resources.clear()


app = FastAPI(
    title="Explainable Credit Scoring API",
    description="Probability of default, decision and reason codes for a credit card client.",
    version="1.0.0",
    lifespan=lifespan,
)


DEMO_PAGE = Path(__file__).parent / "static" / "demo.html"


@app.get("/", include_in_schema=False)
def demo() -> FileResponse:
    """A small web page to try the model in the browser: it calls /predict and shows the reasons."""
    return FileResponse(DEMO_PAGE)


@app.get("/health", response_model=Health)
def health() -> dict:
    """Used by monitoring tools and by Docker's health check: is the API up, and which model does it serve?"""
    info = resources.get("info", {})
    return {
        "status": "ok",
        "model_loaded": "model" in resources,
        "model_name": info.get("name"),
        "model_version": info.get("version"),
    }


@app.post("/predict", response_model=Prediction)
def predict(client: Client) -> Prediction:
    row = pd.DataFrame([client.model_dump()])[FEATURES]  # same column order as in training
    result = explain_client(resources["model"], row, explainer=resources["explainer"])
    return Prediction(model_version=resources["info"].get("version"), threshold=THRESHOLD, **result)
