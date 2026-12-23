import numpy as np
import pandas as pd

SERVICE_COLS = [
    "PhoneService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]


def add_business_features(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw Telco fields and engineer domain-specific churn features.
    Used identically during training and live FastAPI inference (zero skew).
    """
    data = df.copy()

    # 1. Defensive cleaning: raw CSV mein tenure=0 rows par TotalCharges blank string (" ") hota hai
    data["tenure"] = pd.to_numeric(data["tenure"], errors="coerce").fillna(0)
    data["MonthlyCharges"] = pd.to_numeric(data["MonthlyCharges"], errors="coerce").fillna(0.0)
    data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")
    data["TotalCharges"] = data["TotalCharges"].fillna(data["MonthlyCharges"] * data["tenure"])

    # 2. Total active services count (ecosystem lock-in measure)
    data["Total_Active_Services"] = (data[SERVICE_COLS] == "Yes").sum(axis=1)

    # 3. Historical average monthly spend vs current monthly bill
    safe_tenure = data["tenure"].clip(lower=1)
    data["Avg_Monthly_Spend"] = np.where(
        data["tenure"] > 0,
        data["TotalCharges"] / safe_tenure,
        data["MonthlyCharges"],
    ).round(2)

    # 4. Recent bill spike indicator (1.0 se zyada matlab current bill historical avg se mehenga hai)
    data["Charge_Growth_Ratio"] = (
        data["MonthlyCharges"] / pd.Series(data["Avg_Monthly_Spend"]).clip(lower=1.0)
    ).round(3)

    # 5. Effective cost burden per active service
    data["Charges_Per_Service"] = (
        data["MonthlyCharges"] / (data["Total_Active_Services"] + 1)
    ).round(2)

    # 6. Auto-pay friction flag (manual payment wale zyada churn karte hain)
    data["Has_AutoPay"] = (
        data["PaymentMethod"]
        .astype(str)
        .str.contains("automatic", case=False, na=False)
        .astype(int)
    )

    # 7. High-risk month-to-month contract flag
    data["Is_MonthToMonth"] = (data["Contract"] == "Month-to-month").astype(int)

    return data
