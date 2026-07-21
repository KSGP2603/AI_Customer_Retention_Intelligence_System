import os
import joblib # type: ignore
import pandas as pd # type: ignore
import numpy as np


def load_model_files(models_path):
    best_model = joblib.load(os.path.join(models_path, "best_model.pkl"))
    scaler = joblib.load(os.path.join(models_path, "scaler.pkl"))
    feature_columns = joblib.load(os.path.join(models_path, "feature_columns.pkl"))
    return best_model, scaler, feature_columns

def prepare_input(input_data, feature_columns):
    input_df = pd.DataFrame([input_data])

    # Add missing columns
    for col in feature_columns:
        if col not in input_df.columns:
            input_df[col] = 0

    # Keep only training feature columns in correct order
    input_df = input_df[feature_columns]

    return input_df


def classify_risk(prob):
    if prob >= 0.75:
        return "High Risk"
    elif prob >= 0.40:
        return "Medium Risk"
    return "Low Risk"


def recommend_action(risk_segment):
    if risk_segment == "High Risk":
        return "Immediate retention offer"
    elif risk_segment == "Medium Risk":
        return "Follow-up call and loyalty benefits"
    return "Regular engagement"


def predict_customer_churn(input_data, models_path):
    best_model, scaler, feature_columns = load_model_files(models_path)

    input_df = prepare_input(input_data, feature_columns)

    model_name = type(best_model).__name__

    if model_name == "LogisticRegression":
        model_input = scaler.transform(input_df)
    else:
        model_input = input_df

    prediction = best_model.predict(model_input)[0]

    if hasattr(best_model, "predict_proba"):
        churn_probability = float(best_model.predict_proba(model_input)[0][1])
    else:
        churn_probability = 0.0

    risk_segment = classify_risk(churn_probability)
    recommendation = recommend_action(risk_segment)

    result = {
        "Predicted_Churn": int(prediction),
        "Churn_Probability": round(churn_probability, 4),
        "Risk_Segment": risk_segment,
        "Retention_Recommendation": recommendation
    }

    return result


# if __name__ == "__main__":
#     base_path = r"D:\AI_CUST_RET_SYS"
#     models_path = os.path.join(base_path, "models")

#     sample_customer = {
#         "Age": 35,
#         "Gender": 1,
#         "Tenure": 24,
#         "Usage Frequency": 15,
#         "Support Calls": 2,
#         "Payment Delay": 1,
#         "Subscription Type": 0,
#         "Contract Length": 1,
#         "Total Spend": 500,
#         "Last Interaction": 10
#     }

#     result = predict_customer_churn(sample_customer, models_path)

#     print("Prediction Result:")
#     for key, value in result.items():
#         print(f"{key}: {value}")

if __name__ == "__main__":
    from dotenv import load_dotenv # type: ignore
    load_dotenv()

    base_path = os.getenv("PROJECT_BASE_PATH", ".")
    models_path = os.path.join(base_path, os.getenv("MODELS_PATH", "models"))

    sample_customer = {
        "Age": 35,
        "Gender": 1,
        "Tenure": 24,
        "Usage Frequency": 15,
        "Support Calls": 2,
        "Payment Delay": 1,
        "Subscription Type": 0,
        "Contract Length": 1,
        "Total Spend": 500,
        "Last Interaction": 10
    }

    print("Models path:", models_path)
    print("Path exists:", os.path.exists(models_path))

    result = predict_customer_churn(sample_customer, models_path)

    print("Prediction Result:")
    for key, value in result.items():
        print(f"{key}: {value}")