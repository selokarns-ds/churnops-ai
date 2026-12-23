import json
import os
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap

from src.features import add_business_features

DATA_PATH = Path("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")
MODEL_PATH = Path("models/churn_v2_pipeline.joblib")
META_PATH = Path("models/model_metadata.json")


def _clean_feature_label(raw_name: str, customer_row: pd.Series) -> str:
    """Convert ColumnTransformer feature names into clear business risk reasons."""
    name = raw_name.replace("num__", "").replace("cat__", "")

    friendly_map = {
        "tenure": f"Low customer tenure ({int(customer_row.get('tenure', 0))} months)",
        "MonthlyCharges": f"High monthly bill (${float(customer_row.get('MonthlyCharges', 0)):.2f}/mo)",
        "TotalCharges": f"Low cumulative spend (${float(customer_row.get('TotalCharges', 0)):.2f})",
        "Total_Active_Services": f"Low service lock-in ({int(customer_row.get('Total_Active_Services', 0))} active add-ons)",
        "Charge_Growth_Ratio": f"Recent bill increase (ratio: {float(customer_row.get('Charge_Growth_Ratio', 1.0)):.2f}x)",
        "Charges_Per_Service": f"High cost per service (${float(customer_row.get('Charges_Per_Service', 0)):.2f})",
        "Has_AutoPay": "Manual payment method (no auto-pay)",
        "Is_MonthToMonth": "Month-to-month contract (no lock-in)",
        "Contract_Month-to-month": "Month-to-month contract (no lock-in)",
        "InternetService_Fiber optic": "Fiber optic plan (higher churn segment)",
        "PaymentMethod_Electronic check": "Paying via Electronic Check",
        "OnlineSecurity_No": "No Online Security add-on",
        "TechSupport_No": "No Tech Support add-on",
        "PaperlessBilling_Yes": "Paperless billing enabled",
    }
    if name in friendly_map:
        return friendly_map[name]

    # Generic fallback for any other one-hot column (e.g., StreamingTV_Yes)
    if "_" in name:
        col, val = name.rsplit("_", 1)
        return f"{col}: {val}"
    return name


class ChurnExplainerEngine:
    def __init__(self):
        self.pipeline = joblib.load(MODEL_PATH)
        self.metadata = json.loads(META_PATH.read_text(encoding="utf-8"))
        self.threshold = float(self.metadata["optimal_threshold"])
        self.medium_threshold = float(self.metadata["risk_tiers"]["Medium"])

        self.preprocessor = self.pipeline.named_steps["preprocessor"]
        self.model = self.pipeline.named_steps["model"]
        self.feature_names = list(self.preprocessor.get_feature_names_out())

        # Small background sample for fast, accurate SHAP (works for both Linear & Tree models)
        bg_raw = pd.read_csv(DATA_PATH).sample(n=200, random_state=42)
        bg_feat = add_business_features(bg_raw).drop(columns=["customerID", "Churn"], errors="ignore")
        self.X_bg = self.preprocessor.transform(bg_feat)

        model_type = type(self.model).__name__.lower()
        if "logistic" in model_type:
            self.explainer = shap.LinearExplainer(self.model, self.X_bg)
        else:
            self.explainer = shap.TreeExplainer(self.model)

    def get_risk_tier(self, prob: float) -> str:
        if prob >= self.threshold:
            return "High"
        if prob >= self.medium_threshold:
            return "Medium"
        return "Low"

    def score_and_explain(self, customer_dict: dict[str, Any]) -> dict[str, Any]:
        """Score a single customer dict and return risk score, tier, top-3 SHAP reasons, and pitch."""
        df_raw = pd.DataFrame([customer_dict])
        df_feat = add_business_features(df_raw).drop(columns=["customerID", "Churn"], errors="ignore")

        prob = float(self.pipeline.predict_proba(df_feat)[0, 1])
        risk_tier = self.get_risk_tier(prob)

        # Compute SHAP values for this customer
        X_trans = self.preprocessor.transform(df_feat)
        shap_vals = self.explainer.shap_values(X_trans)

        # Normalize SHAP output shape across binary models (1D array of n_features)
        if isinstance(shap_vals, list):
            vals = np.asarray(shap_vals[-1])[0]
        else:
            arr = np.asarray(shap_vals)
            vals = arr[0, :, 1] if arr.ndim == 3 else arr[0]

        # Rank features pushing churn probability UP (positive SHAP values)
        feat_impacts = sorted(
            zip(self.feature_names, vals),
            key=lambda x: x[1],
            reverse=True,
        )

        top_reasons = []
        seen_labels = set()
        row_series = df_feat.iloc[0]

        for fname, impact in feat_impacts:
            if impact <= 0:
                continue
            label = _clean_feature_label(fname, row_series)
            if label not in seen_labels:
                seen_labels.add(label)
                top_reasons.append({"reason": label, "shap_impact": round(float(impact), 4)})
            if len(top_reasons) == 3:
                break

        pitch = self.generate_retention_pitch(customer_dict, prob, risk_tier, top_reasons)

        return {
            "churn_probability": round(prob, 4),
            "churn_risk_score_pct": round(prob * 100, 2),
            "risk_tier": risk_tier,
            "threshold_used": self.threshold,
            "top_3_reasons": top_reasons,
            "retention_pitch": pitch,
        }

    def generate_retention_pitch(
        self,
        customer: dict[str, Any],
        prob: float,
        risk_tier: str,
        top_reasons: list[dict[str, Any]],
    ) -> dict[str, str]:
        """Generate tailored retention offer & call script (Gemini API if key set, else smart fallback)."""
        reason_texts = [r["reason"] for r in top_reasons]
        monthly_bill = float(customer.get("MonthlyCharges", 0))
        contract = customer.get("Contract", "Month-to-month")

        # Optional live Gemini call if GEMINI_API_KEY is configured
        api_key = os.getenv("GEMINI_API_KEY")
        if api_key:
            try:
                from google import genai

                client = genai.Client(api_key=api_key)
                prompt = (
                    f"You are a telecom retention specialist. A customer has {prob*100:.1f}% churn risk ({risk_tier} tier), "
                    f"monthly bill ${monthly_bill:.2f}, contract '{contract}'. "
                    f"Top churn drivers: {', '.join(reason_texts)}. "
                    "Return JSON with exactly two short keys: 'recommended_offer' (max 15 words, max 20% discount cap) "
                    "and 'call_script' (2 concise empathetic sentences for a call-center agent)."
                )
                resp = client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
                text = resp.text.strip().removeprefix("```json").removesuffix("```").strip()
                parsed = json.loads(text)
                if "recommended_offer" in parsed and "call_script" in parsed:
                    return {
                        "source": "gemini-2.5-flash",
                        "recommended_offer": parsed["recommended_offer"],
                        "call_script": parsed["call_script"],
                    }
            except Exception:
                pass  # Fall back cleanly if API call fails

        # Deterministic smart fallback (zero-latency, demo-safe)
        if risk_tier == "High":
            offer = (
                "15% bill discount for 3 months + free Tech Support on 1-year plan switch"
                if contract == "Month-to-month"
                else "20% loyalty discount for 3 months + priority support upgrade"
            )
            script = (
                f"Hi, we noticed your current ${monthly_bill:.2f}/mo plan may not be giving you the best value "
                f"(especially around {reason_texts[0] if reason_texts else 'your plan setup'}). "
                f"We'd love to apply a {offer} today with zero service interruption."
            )
        elif risk_tier == "Medium":
            offer = "10% auto-pay loyalty credit + complimentary Online Security for 3 months"
            script = (
                f"Hi, as a valued customer on our ${monthly_bill:.2f}/mo plan, you're eligible for a {offer}. "
                "Would you like me to activate this on your account right now?"
            )
        else:
            offer = "No discount needed — standard loyalty check-in"
            script = "Customer is in the Low-Risk tier. Maintain standard engagement and avoid unnecessary margin dilution."

        return {
            "source": "rule-based-fallback",
            "recommended_offer": offer,
            "call_script": script,
        }


if __name__ == "__main__":
    engine = ChurnExplainerEngine()
    sample_df = pd.read_csv(DATA_PATH)
    # Pick one high-risk looking customer (Month-to-month + Fiber optic)
    sample_customer = (
        sample_df[(sample_df["Contract"] == "Month-to-month") & (sample_df["InternetService"] == "Fiber optic")]
        .iloc[0]
        .to_dict()
    )

    result = engine.score_and_explain(sample_customer)
    print(json.dumps(result, indent=2))
