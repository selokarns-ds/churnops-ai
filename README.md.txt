# 🚀 Advanced Predictive Telco Churn & Retention Engine

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-%23F7931E.svg?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Power BI](https://img.shields.io/badge/power_bi-F2C811?style=for-the-badge&logo=powerbi&logoColor=black)

## 📌 Executive Summary
Customer retention is significantly more cost-effective than customer acquisition in the telecommunications industry. **Advanced-Predictive-Telco-Churn-Retention-Engine
** is an end-to-end Machine Learning and Business Intelligence solution designed to identify high-risk customers before they churn and simulate the financial impact of proactive retention strategies.

## 🧠 The Machine Learning Engine
Standard models struggled with the highly imbalanced nature of the dataset (where loyal customers heavily outnumbered churners). To solve this:
* **Handling Imbalance:** Applied **SMOTE** (Synthetic Minority Over-sampling Technique) to generate synthetic data for the minority class.
* **Algorithm:** Trained a robust Logistic Regression model on the balanced data.
* **Pro-Level Result:** Prioritized 'Recall' over sheer accuracy to ensure the business doesn't miss at-risk customers. The SMOTE-enhanced model successfully captured **79% of all actual churners** (a massive improvement from the 51% baseline).

## 📊 The Power BI Dashboard (Prescriptive Analytics)
The backend model generated a dynamic `Risk_Tier` and `Churn_Risk_Score_%` for every customer, which was seamlessly integrated into an enterprise-grade Power BI dashboard.

### Key Features:
1. **Dynamic Risk Segmentation:** Visualized 'Revenue at Risk' across distinct customer segments.
2. **Interactive What-If Parameter:** Built a custom DAX-powered 'Retention Simulator'. Business managers can adjust a slider to apply hypothetical retention discounts (e.g., 10%) and instantly visualize the **Net Revenue Saved**.
3. **Cross-Filtering & Tooltips:** Embedded custom report page tooltips to reveal hidden customer tenure distributions without cluttering the main canvas.

## 📸 Dashboard Preview
![Main Dashboard](./dashboard/main_dashboard.png)
![Tenure Tooltip](./dashboard/Tenure Tooltip.png)
![Internet Service Tooltip](./Internet Service Tooltip.png)


## 💡 Key Insights & Business Impact
This project bridges the gap between raw data and actionable business strategy by leveraging Machine Learning and Power BI:

* **Revenue Protection:** Successfully identified high-risk customers, quantifying the exact **Revenue at Risk** to help the business prioritize retention efforts.
* **Behavioral Trends:** Revealed that customers on **Month-to-Month contracts** and those using **Electronic Check** payment methods have a significantly higher probability of churning.
* **Proactive Segmentation:** The ML model dynamically categorizes the user base into **High, Medium, and Low-Risk tiers**, enabling the marketing team to launch highly targeted retention campaigns.
* **Service Quality Analysis:** Highlighted the direct correlation between specific **Internet Services** (e.g., Fiber Optic vs. DSL) and customer loyalty, providing actionable feedback for the product team.

## ⚙️ Project Structure
```text
├── data/                   # Raw and BI-ready enriched datasets
├── models/                 # Serialized model and scaler (.joblib)
├── notebooks/              # Data cleaning, EDA, SMOTE, and Model training
├── dashboard/              # Power BI (.pbix) file and visual assets
└── README.md               # Project documentation
