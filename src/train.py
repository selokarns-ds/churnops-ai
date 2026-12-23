import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline as SklearnPipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.features import add_business_features

DATA_PATH = Path("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")
MODELS_DIR = Path("models")
RANDOM_STATE = 42


def build_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    num_pipe = SklearnPipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = SklearnPipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols),
        ]
    )


def get_candidates() -> dict:
    return {
        "LogReg_SMOTE": (
            True,
            LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        ),
        "LightGBM_SMOTE": (
            True,
            LGBMClassifier(
                n_estimators=300,
                learning_rate=0.05,
                max_depth=5,
                num_leaves=31,
                random_state=RANDOM_STATE,
                verbose=-1,
            ),
        ),
        "LightGBM_Balanced": (
            False,
            LGBMClassifier(
                n_estimators=300,
                learning_rate=0.05,
                max_depth=5,
                num_leaves=31,
                class_weight="balanced",
                random_state=RANDOM_STATE,
                verbose=-1,
            ),
        ),
        "CatBoost_Balanced": (
            False,
            CatBoostClassifier(
                iterations=400,
                learning_rate=0.05,
                depth=5,
                auto_class_weights="Balanced",
                random_seed=RANDOM_STATE,
                verbose=0,
            ),
        ),
    }


def make_pipeline(num_cols: list[str], cat_cols: list[str], use_smote: bool, model):
    preprocessor = build_preprocessor(num_cols, cat_cols)
    if use_smote:
        return ImbPipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("smote", SMOTE(random_state=RANDOM_STATE)),
                ("model", model),
            ]
        )
    return SklearnPipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )


def tune_business_threshold(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    monthly_charges: np.ndarray,
    discount_pct: float = 0.20,
    discount_months: int = 3,
    save_rate: float = 0.35,
    retained_months: int = 6,
) -> tuple[float, float]:
    """Find threshold maximizing expected net retention profit on OOF predictions."""
    best_threshold = 0.50
    best_net_value = -np.inf

    for thr in np.arange(0.30, 0.71, 0.02):
        preds = (y_proba >= thr).astype(int)
        targeted_mask = preds == 1
        true_churn_targeted = (preds == 1) & (y_true == 1)

        offer_cost = (monthly_charges[targeted_mask] * discount_pct * discount_months).sum()
        gross_saved = (monthly_charges[true_churn_targeted] * save_rate * retained_months).sum()
        net_value = float(gross_saved - offer_cost)

        if net_value > best_net_value:
            best_net_value = net_value
            best_threshold = round(float(thr), 2)

    return best_threshold, round(best_net_value, 2)


def main():
    print("Loading raw dataset...")
    raw_df = pd.read_csv(DATA_PATH)
    df = add_business_features(raw_df)

    y = (df["Churn"] == "Yes").astype(int)
    X = df.drop(columns=["customerID", "Churn"])

    # Pandas 3.x safe column split (handles StringDtype + object cleanly)
    num_cols = X.select_dtypes(include=["number"]).columns.tolist()
    cat_cols = X.select_dtypes(exclude=["number"]).columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )

    print(f"Train shape: {X_train.shape} | Holdout Test shape: {X_test.shape}")
    print(f"Numeric features: {len(num_cols)} | Categorical features: {len(cat_cols)}\n")

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    candidates = get_candidates()

    results = []
    oof_store = {}

    for name, (use_smote, model_template) in candidates.items():
        oof_proba = np.zeros(len(X_train))

        for train_idx, val_idx in skf.split(X_train, y_train):
            X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
            y_tr = y_train.iloc[train_idx]

            # Fresh model instance per fold
            _, fresh_model = get_candidates()[name]
            pipe = make_pipeline(num_cols, cat_cols, use_smote, fresh_model)
            pipe.fit(X_tr, y_tr)
            oof_proba[val_idx] = pipe.predict_proba(X_val)[:, 1]

        oof_preds = (oof_proba >= 0.50).astype(int)
        pr_auc = average_precision_score(y_train, oof_proba)
        roc_auc = roc_auc_score(y_train, oof_proba)
        recall = recall_score(y_train, oof_preds)
        precision = precision_score(y_train, oof_preds)
        f1 = f1_score(y_train, oof_preds)

        results.append(
            {
                "Model": name,
                "PR_AUC": round(pr_auc, 4),
                "ROC_AUC": round(roc_auc, 4),
                "Recall@0.5": round(recall, 4),
                "Precision@0.5": round(precision, 4),
                "F1@0.5": round(f1, 4),
            }
        )
        oof_store[name] = oof_proba

    results_df = pd.DataFrame(results).sort_values(by="PR_AUC", ascending=False)
    print("=== 5-Fold Leak-Free CV Benchmark (Sorted by PR-AUC) ===")
    print(results_df.to_string(index=False))

    best_model_name = results_df.iloc[0]["Model"]
    best_oof_proba = oof_store[best_model_name]

    opt_thr, est_oof_roi = tune_business_threshold(
        y_true=y_train.to_numpy(),
        y_proba=best_oof_proba,
        monthly_charges=X_train["MonthlyCharges"].to_numpy(),
    )

    print(f"\nWinner Model: {best_model_name}")
    print(f"Optimal Business Threshold (OOF): {opt_thr} | Est. OOF Net Value Saved: ${est_oof_roi:,.2f}")

    # Refit winning pipeline on full training set
    use_smote, final_model = get_candidates()[best_model_name]
    final_pipeline = make_pipeline(num_cols, cat_cols, use_smote, final_model)
    final_pipeline.fit(X_train, y_train)

    # Final untouched holdout test evaluation
    test_proba = final_pipeline.predict_proba(X_test)[:, 1]
    test_preds = (test_proba >= opt_thr).astype(int)

    test_pr_auc = round(float(average_precision_score(y_test, test_proba)), 4)
    test_roc_auc = round(float(roc_auc_score(y_test, test_proba)), 4)
    test_recall = round(float(recall_score(y_test, test_preds)), 4)
    test_precision = round(float(precision_score(y_test, test_preds)), 4)
    test_f1 = round(float(f1_score(y_test, test_preds)), 4)

    print("\n=== Final Holdout Test Set Performance (At Optimal Threshold) ===")
    print(f"PR-AUC: {test_pr_auc} | ROC-AUC: {test_roc_auc}")
    print(classification_report(y_test, test_preds, target_names=["Retained (0)", "Churn (1)"]))
    print("Confusion Matrix:\n", confusion_matrix(y_test, test_preds))

    # Save artifacts
    MODELS_DIR.mkdir(exist_ok=True)
    model_path = MODELS_DIR / "churn_v2_pipeline.joblib"
    joblib.dump(final_pipeline, model_path)

    metadata = {
        "winning_model": best_model_name,
        "optimal_threshold": opt_thr,
        "risk_tiers": {
            "High": opt_thr,
            "Medium": round(opt_thr * 0.55, 2),
        },
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "cv_benchmark": results_df.to_dict(orient="records"),
        "holdout_test_metrics": {
            "pr_auc": test_pr_auc,
            "roc_auc": test_roc_auc,
            "recall": test_recall,
            "precision": test_precision,
            "f1": test_f1,
        },
    }
    meta_path = MODELS_DIR / "model_metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"\nSaved pipeline -> {model_path}")
    print(f"Saved metadata -> {meta_path}")


if __name__ == "__main__":
    main()
