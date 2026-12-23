import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import Column, DateTime, Float, Integer, String, Text, create_engine, desc
from sqlalchemy.orm import DeclarativeBase, sessionmaker

from src.explain_pitch import ChurnExplainerEngine, _clean_feature_label
from src.features import add_business_features

load_dotenv()

RAW_DATA_PATH = Path("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")
V1_CSV_PATH = Path("data/AdvDab_PowerBI_Ready.csv")


def _get_database_url() -> str:
    url = os.getenv("DATABASE_URL", "").strip()
    if not url:
        raise ValueError("DATABASE_URL .env file mein set nahi hai.")
    if url.startswith("postgres://"):
        url = url.replace("postgres://", "postgresql://", 1)
    return url


def _detect_v1_conventions() -> dict[str, bool]:
    """Match V1 CSV data types & scaling so Power BI DAX never breaks."""
    if not V1_CSV_PATH.exists():
        return {"churn_numeric": False, "score_is_100": True, "risk_has_suffix": False}
    sample = pd.read_csv(V1_CSV_PATH, nrows=20)
    churn_numeric = bool(pd.api.types.is_numeric_dtype(sample["Churn"]))
    score_is_100 = float(sample["Churn_Risk_Score_%"].max()) > 1.05
    risk_has_suffix = any("Risk" in str(v) for v in sample["Risk_Tier"].dropna().unique())
    return {
        "churn_numeric": churn_numeric,
        "score_is_100": score_is_100,
        "risk_has_suffix": risk_has_suffix,
    }


V1_CONV = _detect_v1_conventions()

# pool_pre_ping=True Neon ke serverless auto-sleep connection drops ko handle karta hai
engine = create_engine(_get_database_url(), pool_pre_ping=True)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)


class Base(DeclarativeBase):
    pass


class TelcoPrediction(Base):
    __tablename__ = "telco_churn_predictions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    customerID = Column(String(64), index=True, nullable=False)

    # Exact 23 V1 Power BI columns
    gender = Column(String(20))
    SeniorCitizen = Column(Integer)
    Partner = Column(String(10))
    Dependents = Column(String(10))
    tenure = Column(Integer)
    PhoneService = Column(String(10))
    MultipleLines = Column(String(30))
    InternetService = Column(String(30))
    OnlineSecurity = Column(String(30))
    OnlineBackup = Column(String(30))
    DeviceProtection = Column(String(30))
    TechSupport = Column(String(30))
    StreamingTV = Column(String(30))
    StreamingMovies = Column(String(30))
    Contract = Column(String(30))
    PaperlessBilling = Column(String(10))
    PaymentMethod = Column(String(50))
    MonthlyCharges = Column(Float)
    TotalCharges = Column(Float)
    Churn = Column(Integer if V1_CONV["churn_numeric"] else String(10), nullable=True)
    Predicted_Churn = Column(Integer)
    churn_risk_score_pct = Column("Churn_Risk_Score_%", Float)
    Risk_Tier = Column(String(20))

    # V2 Explainable AI & Live Metadata columns
    Top_Risk_Reason = Column(String(160))
    Recommended_Offer = Column(Text)
    Scored_At = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))


def format_risk_tier(tier: str) -> str:
    if V1_CONV["risk_has_suffix"] and not tier.endswith("Risk"):
        return f"{tier} Risk"
    return tier


def format_score(prob: float) -> float:
    return round(prob * 100, 2) if V1_CONV["score_is_100"] else round(prob, 4)


def init_db() -> None:
    Base.metadata.create_all(bind=engine)


def save_live_prediction(customer: dict[str, Any], result: dict[str, Any]) -> int:
    """Insert a single live-scored customer from FastAPI into Neon PostgreSQL."""
    init_db()
    prob = float(result["churn_probability"])
    threshold = float(result["threshold_used"])
    top_reasons = result.get("top_3_reasons", [])
    top_reason_str = top_reasons[0]["reason"] if top_reasons else "Low overall churn risk"
    offer_str = result.get("retention_pitch", {}).get("recommended_offer", "")

    tenure_val = int(customer.get("tenure", 0))
    monthly_val = float(customer.get("MonthlyCharges", 0.0))
    total_val = customer.get("TotalCharges")
    total_val = float(total_val) if total_val is not None else round(tenure_val * monthly_val, 2)

    row = TelcoPrediction(
        customerID=customer.get("customerID") or f"LIVE-{uuid.uuid4().hex[:8].upper()}",
        gender=customer["gender"],
        SeniorCitizen=int(customer["SeniorCitizen"]),
        Partner=customer["Partner"],
        Dependents=customer["Dependents"],
        tenure=tenure_val,
        PhoneService=customer["PhoneService"],
        MultipleLines=customer["MultipleLines"],
        InternetService=customer["InternetService"],
        OnlineSecurity=customer["OnlineSecurity"],
        OnlineBackup=customer["OnlineBackup"],
        DeviceProtection=customer["DeviceProtection"],
        TechSupport=customer["TechSupport"],
        StreamingTV=customer["StreamingTV"],
        StreamingMovies=customer["StreamingMovies"],
        Contract=customer["Contract"],
        PaperlessBilling=customer["PaperlessBilling"],
        PaymentMethod=customer["PaymentMethod"],
        MonthlyCharges=monthly_val,
        TotalCharges=total_val,
        Churn=None,  # Live customer has not churned yet
        Predicted_Churn=int(prob >= threshold),
        churn_risk_score_pct=format_score(prob),
        Risk_Tier=format_risk_tier(result["risk_tier"]),
        Top_Risk_Reason=top_reason_str,
        Recommended_Offer=offer_str,
        Scored_At=datetime.now(timezone.utc),
    )

    with SessionLocal() as session:
        session.add(row)
        session.commit()
        session.refresh(row)
        return int(row.id)


def get_recent_predictions(limit: int = 10) -> list[dict[str, Any]]:
    with SessionLocal() as session:
        rows = (
            session.query(TelcoPrediction)
            .order_by(desc(TelcoPrediction.id))
            .limit(limit)
            .all()
        )
        return [
            {
                "id": r.id,
                "customerID": r.customerID,
                "Contract": r.Contract,
                "MonthlyCharges": r.MonthlyCharges,
                "Churn_Risk_Score_%": r.churn_risk_score_pct,
                "Risk_Tier": r.Risk_Tier,
                "Top_Risk_Reason": r.Top_Risk_Reason,
                "Scored_At": r.Scored_At.isoformat() if r.Scored_At else None,
            }
            for r in rows
        ]


def seed_initial_data() -> None:
    """Score all 7,043 Telco customers with V2 pipeline + SHAP top reason and push to Neon DB."""
    print(f"V1 schema auto-detected: {V1_CONV}")
    print("Recreating table 'telco_churn_predictions' on Neon PostgreSQL...")
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)

    ml = ChurnExplainerEngine()
    raw_df = pd.read_csv(RAW_DATA_PATH)
    df_feat = add_business_features(raw_df)
    X_all = df_feat.drop(columns=["customerID", "Churn"])

    print("Running V2 batch predictions & SHAP top-reason extraction...")
    probs = ml.pipeline.predict_proba(X_all)[:, 1]
    X_trans = ml.preprocessor.transform(X_all)
    shap_vals = ml.explainer.shap_values(X_trans)

    if isinstance(shap_vals, list):
        vals_matrix = np.asarray(shap_vals[-1])
    else:
        arr = np.asarray(shap_vals)
        vals_matrix = arr[:, :, 1] if arr.ndim == 3 else arr

    now_utc = datetime.now(timezone.utc)
    records = []

    for i in range(len(df_feat)):
        row = df_feat.iloc[i]
        prob = float(probs[i])
        tier = ml.get_risk_tier(prob)
        top_idx = int(np.argmax(vals_matrix[i]))
        top_reason = _clean_feature_label(ml.feature_names[top_idx], row)

        churn_raw = row["Churn"]
        churn_val = (1 if churn_raw == "Yes" else 0) if V1_CONV["churn_numeric"] else str(churn_raw)

        offer = (
            "15% 3-mo discount + free Tech Support (1-yr switch)"
            if tier == "High"
            else ("10% auto-pay credit + Online Security" if tier == "Medium" else "Standard loyalty check-in")
        )

        records.append(
            {
                "customerID": str(row["customerID"]),
                "gender": str(row["gender"]),
                "SeniorCitizen": int(row["SeniorCitizen"]),
                "Partner": str(row["Partner"]),
                "Dependents": str(row["Dependents"]),
                "tenure": int(row["tenure"]),
                "PhoneService": str(row["PhoneService"]),
                "MultipleLines": str(row["MultipleLines"]),
                "InternetService": str(row["InternetService"]),
                "OnlineSecurity": str(row["OnlineSecurity"]),
                "OnlineBackup": str(row["OnlineBackup"]),
                "DeviceProtection": str(row["DeviceProtection"]),
                "TechSupport": str(row["TechSupport"]),
                "StreamingTV": str(row["StreamingTV"]),
                "StreamingMovies": str(row["StreamingMovies"]),
                "Contract": str(row["Contract"]),
                "PaperlessBilling": str(row["PaperlessBilling"]),
                "PaymentMethod": str(row["PaymentMethod"]),
                "MonthlyCharges": float(row["MonthlyCharges"]),
                "TotalCharges": float(row["TotalCharges"]),
                "Churn": churn_val,
                "Predicted_Churn": int(prob >= ml.threshold),
                "Churn_Risk_Score_%": format_score(prob),
                "Risk_Tier": format_risk_tier(tier),
                "Top_Risk_Reason": top_reason,
                "Recommended_Offer": offer,
                "Scored_At": now_utc,
            }
        )

    print(f"Uploading {len(records)} rows to Neon Cloud DB in batches of 1,000...")
    table = TelcoPrediction.__table__
    with engine.begin() as conn:
        for start in range(0, len(records), 1000):
            conn.execute(table.insert(), records[start : start + 1000])
            print(f"  Uploaded {min(start + 1000, len(records))}/{len(records)} rows")

    print("Cloud PostgreSQL seed complete!")


if __name__ == "__main__":
    seed_initial_data()
