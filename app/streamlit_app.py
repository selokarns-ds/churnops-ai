import os
import pandas as pd
import requests
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")

st.set_page_config(
    page_title="ChurnOps AI | Retention Ops Desk",
    page_icon="📡",
    layout="wide",
)

st.title("ChurnOps AI — Live Churn Scoring & Retention Desk")

st.caption("Live FastAPI + SHAP Explainability + Automated Neon Cloud PostgreSQL Sync")

# --- Top API Health Status ---
with st.sidebar:
    st.header("System Status")
    try:
        health = requests.get(f"{API_BASE_URL}/health", timeout=3).json()
        st.success("FastAPI Backend: Online")
        st.write(f"**Model:** `{health.get('winning_model')}`")
        st.write(f"**High-Risk Cutoff:** `{health.get('optimal_threshold')}`")
    except Exception:
        st.error("FastAPI Backend: Offline")
        st.info("Start the API server locally using: uvicorn api.main:app --reload")

    st.divider()
    save_to_db = st.toggle("Sync prediction to Neon Cloud DB", value=True)
    st.caption("When enabled, every live prediction is saved to Neon Cloud PostgreSQL and reflected in Power BI..")

# --- Main Layout: Input Form (Left) + Live AI Output (Right) ---
left_col, right_col = st.columns([1.15, 1.35], gap="large")

with left_col:
    st.subheader("1. Customer Profile")
    with st.form("churn_form"):
        c1, c2 = st.columns(2)
        customer_id = c1.text_input("Customer ID (Optional)", placeholder="Auto-generated if blank")
        contract = c2.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])

        c3, c4 = st.columns(2)
        tenure = c3.slider("Tenure (Months)", min_value=0, max_value=72, value=3)
        monthly_charges = c4.number_input("Monthly Bill ($)", min_value=15.0, max_value=200.0, value=94.5, step=1.0)

        c5, c6 = st.columns(2)
        internet_service = c5.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
        payment_method = c6.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
        )

        with st.expander("Add-ons & Demographics (Optional)", expanded=False):
            a1, a2, a3 = st.columns(3)
            gender = a1.selectbox("Gender", ["Male", "Female"])
            senior = a2.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
            paperless = a3.selectbox("Paperless Billing", ["Yes", "No"])

            b1, b2, b3 = st.columns(3)
            partner = b1.selectbox("Partner", ["No", "Yes"])
            dependents = b2.selectbox("Dependents", ["No", "Yes"])
            phone_service = b3.selectbox("Phone Service", ["Yes", "No"])

            no_net = internet_service == "No"
            addon_opts = ["No internet service"] if no_net else ["No", "Yes"]
            line_opts = ["No phone service"] if phone_service == "No" else ["No", "Yes"]

            d1, d2, d3 = st.columns(3)
            multiple_lines = d1.selectbox("Multiple Lines", line_opts)
            online_security = d2.selectbox("Online Security", addon_opts)
            online_backup = d3.selectbox("Online Backup", addon_opts)

            e1, e2, e3 = st.columns(3)
            device_protection = e1.selectbox("Device Protection", addon_opts)
            tech_support = e2.selectbox("Tech Support", addon_opts)
            streaming_tv = e3.selectbox("Streaming TV", addon_opts)

            streaming_movies = st.selectbox("Streaming Movies", addon_opts)

        submitted = st.form_submit_button("Analyze Risk & Generate Pitch", type="primary", use_container_width=True)

with right_col:
    st.subheader("2. Real-Time Risk & Retention Action")

    if submitted:
        payload = {
            "customerID": customer_id.strip() or None,
            "gender": gender,
            "SeniorCitizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone_service,
            "MultipleLines": multiple_lines,
            "InternetService": internet_service,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment_method,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": round(tenure * monthly_charges, 2),
        }

        with st.spinner("Scoring via FastAPI + SHAP..."):
            try:
                resp = requests.post(
                    f"{API_BASE_URL}/explain",
                    params={"save_to_db": str(save_to_db).lower()},
                    json=payload,
                    timeout=15,
                )
                resp.raise_for_status()
                st.session_state["last_result"] = resp.json()
            except requests.exceptions.ConnectionError:
                st.error("FastAPI se connect nahi ho paya. Check karo Terminal 1 mein `uvicorn` chal raha hai ya nahi.")
            except Exception as e:
                st.error(f"API Error: {e}")

    res = st.session_state.get("last_result")
    if res:
        score = res["churn_risk_score_pct"]
        tier = res["risk_tier"]
        db_id = res.get("db_record_id")

        m1, m2, m3 = st.columns(3)
        m1.metric("Churn Risk Score", f"{score:.1f}%")
        m2.metric("Risk Tier", tier)
        m3.metric("Cloud DB Record", f"#{db_id}" if db_id else "Not Saved")

        if tier == "High":
            st.error("High Churn Risk — Immediate retention outreach required.")
        elif tier == "Medium":
            st.warning("Medium Churn Risk — Proactive loyalty nudge recommended.")
        else:
            st.success("Low Churn Risk — No discount required (protect margin).")

        # Top-3 SHAP Reasons
        st.markdown("#### Top-3 Churn Risk Drivers (SHAP)")
        reasons = res.get("top_3_reasons", [])
        if reasons:
            shap_df = pd.DataFrame(reasons).rename(
                columns={"reason": "Risk Factor", "shap_impact": "SHAP Impact"}
            )
            st.dataframe(shap_df, use_container_width=True, hide_index=True)
        else:
            st.info("No major positive churn drivers detected for this profile.")

        # Retention Pitch Card
        pitch = res.get("retention_pitch", {})
        st.markdown("#### Recommended Offer & Call Script")
        st.info(f"**Offer:** {pitch.get('recommended_offer', '')}")
        st.text_area(
            f"Agent Call Script (Source: {pitch.get('source', 'fallback')})",
            value=pitch.get("call_script", ""),
            height=105,
        )
    else:
        st.info("Left panel mein customer details set karo aur **Analyze Risk & Generate Pitch** par click karo.")

# --- Live Neon Cloud DB Feed ---
st.divider()
st.subheader("3. Live Cloud PostgreSQL Feed (Latest Scored Customers)")
try:
    recent_resp = requests.get(f"{API_BASE_URL}/recent", params={"limit": 10}, timeout=5).json()
    records = recent_resp.get("records", [])
    if records:
        st.dataframe(pd.DataFrame(records), use_container_width=True, hide_index=True)
    else:
        st.caption("No records found in Cloud DB.")
except Exception:
    st.caption("Live DB feed load nahi hua — FastAPI running hona zaroori hai.")
