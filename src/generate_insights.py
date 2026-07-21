import os
import joblib # type: ignore
import numpy as np
import pandas as pd # type: ignore


def detect_target_column(df):
    possible_targets = [
        "Churn", "churn", "Exited", "exited", "Attrition", "attrition",
        "Customer_Status", "customer_status", "Status", "status"
    ]

    for col in possible_targets:
        if col in df.columns:
            return col

    raise ValueError(f"Target column not found. Available columns: {df.columns.tolist()}")


def get_required_column(df, possible_names):
    for name in possible_names:
        for col in df.columns:
            if col.lower() == name.lower():
                return col
    return None


def classify_risk(prob):
    if prob >= 0.75:
        return "High Risk"
    elif prob >= 0.40:
        return "Medium Risk"
    return "Low Risk"


def recommend_action(row, tenure_col=None, monthly_col=None, contract_col=None):
    risk = row["Risk_Segment"]

    if risk == "High Risk":
        if tenure_col and row[tenure_col] <= 12:
            return "Offer onboarding support and discount"
        elif contract_col and str(row[contract_col]).lower() in ["0", "month-to-month", "monthly"]:
            return "Offer long-term contract benefits"
        elif monthly_col and row[monthly_col] > row[monthly_col] * 0.7:
            return "Provide premium retention offer"
        return "Immediate retention offer"

    if risk == "Medium Risk":
        if tenure_col and row[tenure_col] > 24:
            return "Provide loyalty rewards"
        return "Follow-up call and benefits"

    return "Regular engagement"


def generate_insights(input_path, models_path, reports_path, tableau_path, powerbi_path, processed_path):
    df = pd.read_csv(input_path)

    target_column = detect_target_column(df)
    feature_columns = joblib.load(os.path.join(models_path, "feature_columns.pkl"))
    best_model = joblib.load(os.path.join(models_path, "best_model.pkl"))
    scaler = joblib.load(os.path.join(models_path, "scaler.pkl"))

    # Keep only model features
    X = df[feature_columns].copy()

    model_name = type(best_model).__name__
    print("Loaded model:", model_name)

    if model_name == "LogisticRegression":
        X_input = scaler.transform(X)
    else:
        X_input = X

    df["Predicted_Churn"] = best_model.predict(X_input)

    if hasattr(best_model, "predict_proba"):
        df["Churn_Probability"] = best_model.predict_proba(X_input)[:, 1]
    else:
        df["Churn_Probability"] = 0.0

    df["Risk_Segment"] = df["Churn_Probability"].apply(classify_risk)

    tenure_col = get_required_column(df, ["tenure"])
    monthly_col = get_required_column(df, ["MonthlyCharges", "monthlycharges", "monthly_charges"])
    total_col = get_required_column(df, ["TotalCharges", "totalcharges", "total_charges"])
    contract_col = get_required_column(df, ["Contract", "contract"])

    # Estimate customer value
    if monthly_col and tenure_col:
        df["Estimated_Customer_Value"] = df[monthly_col] * df[tenure_col]
    elif monthly_col:
        df["Estimated_Customer_Value"] = df[monthly_col] * 12
    elif total_col:
        df["Estimated_Customer_Value"] = df[total_col]
    else:
        df["Estimated_Customer_Value"] = 0

    # Revenue risk
    df["Estimated_Revenue_Risk"] = df["Churn_Probability"] * df["Estimated_Customer_Value"]

    # Retention recommendation
    df["Retention_Recommendation"] = df.apply(
        lambda row: recommend_action(row, tenure_col, monthly_col, contract_col),
        axis=1
    )

    # High-risk customers
    high_risk_customers = df[df["Risk_Segment"] == "High Risk"].copy()

    # Risk summary
    risk_summary = df.groupby("Risk_Segment", as_index=False).agg(
        Customer_Count=("Risk_Segment", "count"),
        Avg_Churn_Probability=("Churn_Probability", "mean"),
        Total_Revenue_Risk=("Estimated_Revenue_Risk", "sum")
    )

    # Retention summary
    retention_summary = df.groupby("Retention_Recommendation", as_index=False).agg(
        Customer_Count=("Retention_Recommendation", "count"),
        Avg_Churn_Probability=("Churn_Probability", "mean"),
        Total_Revenue_Risk=("Estimated_Revenue_Risk", "sum")
    )

    # Save files
    os.makedirs(reports_path, exist_ok=True)
    os.makedirs(tableau_path, exist_ok=True)
    os.makedirs(powerbi_path, exist_ok=True)
    os.makedirs(processed_path, exist_ok=True)

    df.to_csv(os.path.join(reports_path, "dashboard_ready_dataset.csv"), index=False)
    high_risk_customers.to_csv(os.path.join(reports_path, "high_risk_customers.csv"), index=False)
    risk_summary.to_csv(os.path.join(reports_path, "customer_risk_segments.csv"), index=False)
    retention_summary.to_csv(os.path.join(reports_path, "retention_recommendations.csv"), index=False)

    df.to_csv(os.path.join(tableau_path, "churn_dashboard_dataset.csv"), index=False)
    df.to_csv(os.path.join(powerbi_path, "churn_dashboard_dataset.csv"), index=False)
    df.to_csv(os.path.join(processed_path, "dashboard_ready_dataset.csv"), index=False)

    print("\nBusiness insights generated successfully.")
    print("Saved files:")
    print("- outputs/reports/dashboard_ready_dataset.csv")
    print("- outputs/reports/high_risk_customers.csv")
    print("- outputs/reports/customer_risk_segments.csv")
    print("- outputs/reports/retention_recommendations.csv")
    print("- tableau/churn_dashboard_dataset.csv")
    print("- powerbi/churn_dashboard_dataset.csv")
    print("- data/processed/dashboard_ready_dataset.csv")

    return df, high_risk_customers, risk_summary, retention_summary


# if __name__ == "__main__":
#     base_path = r"D:\AI_CUST_RET_SYS"

#     input_path = os.path.join(base_path, "data", "processed", "feature_engineered_data.csv")
#     models_path = os.path.join(base_path, "models")
#     reports_path = os.path.join(base_path, "outputs", "reports")
#     tableau_path = os.path.join(base_path, "tableau")
#     powerbi_path = os.path.join(base_path, "powerbi")
#     processed_path = os.path.join(base_path, "data", "processed")

#     print("Input path:", input_path)
#     print("File exists:", os.path.exists(input_path))

#     generate_insights(
#         input_path,
#         models_path,
#         reports_path,
#         tableau_path,
#         powerbi_path,
#         processed_path
#     )

if __name__ == "__main__":
    from dotenv import load_dotenv # type: ignore
    load_dotenv()

    base_path = os.getenv("PROJECT_BASE_PATH", ".")

    input_path = os.path.join(
        base_path,
        os.getenv("PROCESSED_DATA_PATH", "data/processed"),
        "feature_engineered_data.csv"
    )
    models_path = os.path.join(base_path, os.getenv("MODELS_PATH", "models"))
    reports_path = os.path.join(base_path, os.getenv("REPORTS_PATH", "outputs/reports"))
    tableau_path = os.path.join(base_path, os.getenv("TABLEAU_PATH", "tableau"))
    powerbi_path = os.path.join(base_path, os.getenv("POWERBI_PATH", "powerbi"))
    processed_path = os.path.join(base_path, os.getenv("PROCESSED_DATA_PATH", "data/processed"))

    print("Input path:", input_path)
    print("File exists:", os.path.exists(input_path))

    generate_insights(
        input_path,
        models_path,
        reports_path,
        tableau_path,
        powerbi_path,
        processed_path
    )