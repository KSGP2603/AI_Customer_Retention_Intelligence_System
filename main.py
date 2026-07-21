import os
from dotenv import load_dotenv # type: ignore

from src.data_preprocessing import preprocess_data
from src.feature_engineering import feature_engineering
from src.train_models import train_models
from src.evaluate_models import evaluate_model
from src.generate_insights import generate_insights
from src.predict import predict_customer_churn


load_dotenv()


def main():
    base_path = os.getenv("PROJECT_BASE_PATH", ".")

    raw_data_path = os.path.join(base_path, os.getenv("RAW_DATA_PATH", "data/raw/customer_churn.csv"))
    processed_path = os.path.join(base_path, os.getenv("PROCESSED_DATA_PATH", "data/processed"))
    models_path = os.path.join(base_path, os.getenv("MODELS_PATH", "models"))
    reports_path = os.path.join(base_path, os.getenv("REPORTS_PATH", "outputs/reports"))
    figures_path = os.path.join(base_path, os.getenv("FIGURES_PATH", "outputs/figures"))
    tableau_path = os.path.join(base_path, os.getenv("TABLEAU_PATH", "tableau"))
    powerbi_path = os.path.join(base_path, os.getenv("POWERBI_PATH", "powerbi"))

    cleaned_data_path = os.path.join(processed_path, "cleaned_customer_churn.csv")
    feature_engineered_path = os.path.join(processed_path, "feature_engineered_data.csv")

    print("=" * 60)
    print("AI Customer Retention Intelligence System Pipeline Started")
    print("=" * 60)

    # Step 1
    print("\n[1/6] Data Preprocessing...")
    preprocess_data(raw_data_path, processed_path, models_path)

    # Step 2
    print("\n[2/6] Feature Engineering...")
    feature_engineering(cleaned_data_path, feature_engineered_path)

    # Step 3
    print("\n[3/6] Model Training...")
    train_models(feature_engineered_path, models_path, reports_path)

    # Step 4
    print("\n[4/6] Model Evaluation...")
    evaluate_model(
        feature_engineered_path,
        models_path,
        reports_path,
        figures_path
    )

    # Step 5
    print("\n[5/6] Business Insights Generation...")
    generate_insights(
        feature_engineered_path,
        models_path,
        reports_path,
        tableau_path,
        powerbi_path,
        processed_path
    )

    # Step 6
    print("\n[6/6] Customer Churn Prediction...")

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

    prediction = predict_customer_churn(sample_customer, models_path)

    print("\nPrediction Result")
    print("-" * 40)

    if prediction["Predicted_Churn"] == 1:
        print("Customer Status           : WILL CHURN")
    else:
        print("Customer Status           : WILL NOT CHURN")

    print(f"Churn Probability         : {prediction['Churn_Probability']:.2%}")
    print(f"Risk Segment              : {prediction['Risk_Segment']}")
    print(f"Retention Recommendation  : {prediction['Retention_Recommendation']}")

    print("\n" + "=" * 60)
    print("Pipeline executed successfully.")
    print("All outputs, models, reports and dashboard datasets generated.")
    print("=" * 60)


if __name__ == "__main__":
    main()