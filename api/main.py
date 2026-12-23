from contextlib import asynccontextmanager
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.db import get_recent_predictions, init_db, save_live_prediction
from src.explain_pitch import ChurnExplainerEngine

ml_engine: Optional[ChurnExplainerEngine] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global ml_engine
    init_db()
    ml_engine = ChurnExplainerEngine()
    yield


app = FastAPI(
    title="ChurnOps AI — Live Churn Scoring & Retention API",
    version="2.0.0",
    lifespan=lifespan,
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class CustomerInput(BaseModel):
    customerID: Optional[str] = Field(default=None, examples=["CUST-9001"])
    gender: Literal["Male", "Female"] = "Male"
    SeniorCitizen: Literal[0, 1] = 0
    Partner: Literal["Yes", "No"] = "No"
    Dependents: Literal["Yes", "No"] = "No"
    tenure: int = Field(default=2, ge=0, le=120)
    PhoneService: Literal["Yes", "No"] = "Yes"
    MultipleLines: Literal["Yes", "No", "No phone service"] = "No"
    InternetService: Literal["DSL", "Fiber optic", "No"] = "Fiber optic"
    OnlineSecurity: Literal["Yes", "No", "No internet service"] = "No"
    OnlineBackup: Literal["Yes", "No", "No internet service"] = "No"
    DeviceProtection: Literal["Yes", "No", "No internet service"] = "No"
    TechSupport: Literal["Yes", "No", "No internet service"] = "No"
    StreamingTV: Literal["Yes", "No", "No internet service"] = "Yes"
    StreamingMovies: Literal["Yes", "No", "No internet service"] = "Yes"
    Contract: Literal["Month-to-month", "One year", "Two year"] = "Month-to-month"
    PaperlessBilling: Literal["Yes", "No"] = "Yes"
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ] = "Electronic check"
    MonthlyCharges: float = Field(default=95.5, ge=0.0, le=500.0)
    TotalCharges: Optional[float] = Field(default=None, ge=0.0)


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "winning_model": ml_engine.metadata["winning_model"],
        "optimal_threshold": ml_engine.threshold,
    }


@app.post("/predict")
def predict_churn(
    customer: CustomerInput,
    save_to_db: bool = Query(default=True, description="Save scored customer to Neon PostgreSQL"),
):
    payload = customer.model_dump()
    if payload["TotalCharges"] is None:
        payload["TotalCharges"] = round(payload["tenure"] * payload["MonthlyCharges"], 2)

    result = ml_engine.score_and_explain(payload)
    db_id = None
    if save_to_db:
        try:
            db_id = save_live_prediction(payload, result)
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"DB sync failed: {e}")

    return {
        "churn_probability": result["churn_probability"],
        "churn_risk_score_pct": result["churn_risk_score_pct"],
        "risk_tier": result["risk_tier"],
        "threshold_used": result["threshold_used"],
        "saved_to_db": save_to_db,
        "db_record_id": db_id,
    }


@app.post("/explain")
def explain_and_pitch(
    customer: CustomerInput,
    save_to_db: bool = Query(default=True, description="Save scored customer to Neon PostgreSQL"),
):
    payload = customer.model_dump()
    if payload["TotalCharges"] is None:
        payload["TotalCharges"] = round(payload["tenure"] * payload["MonthlyCharges"], 2)

    result = ml_engine.score_and_explain(payload)
    db_id = None
    if save_to_db:
        try:
            db_id = save_live_prediction(payload, result)
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"DB sync failed: {e}")

    return {
        **result,
        "saved_to_db": save_to_db,
        "db_record_id": db_id,
    }

@app.get("/")
def root():
    return {"message": "Telco Churn V2 API is live. Open /docs to test endpoints."}

@app.get("/recent")
def recent_scores(limit: int = Query(default=10, ge=1, le=50)):
    return {"records": get_recent_predictions(limit=limit)}
