# import os

# from src.data_preprocessing import preprocess_data
# from src.feature_engineering import feature_engineering
# from src.train_models import train_models
# from src.evaluate_models import evaluate_model
# from src.generate_insights import generate_insights


# def main():
#     base_path = r"D:\AI_CUST_RET_SYS"

#     # Paths
#     raw_data_path = os.path.join(base_path, "data", "raw", "customer_churn.csv")
#     processed_path = os.path.join(base_path, "data", "processed")
#     models_path = os.path.join(base_path, "models")
#     reports_path = os.path.join(base_path, "outputs", "reports")
#     figures_path = os.path.join(base_path, "outputs", "figures")
#     tableau_path = os.path.join(base_path, "tableau")
#     powerbi_path = os.path.join(base_path, "powerbi")

#     cleaned_data_path = os.path.join(processed_path, "cleaned_customer_churn.csv")
#     feature_engineered_path = os.path.join(processed_path, "feature_engineered_data.csv")

#     print("=" * 60)
#     print("AI Customer Retention Intelligence System Pipeline Started")
#     print("=" * 60)

#     # Step 1: Data Preprocessing
#     print("\n[1/5] Data Preprocessing...")
#     preprocess_data(raw_data_path, processed_path, models_path)

#     # Step 2: Feature Engineering
#     print("\n[2/5] Feature Engineering...")
#     feature_engineering(cleaned_data_path, feature_engineered_path)

#     # Step 3: Model Training
#     print("\n[3/5] Model Training...")
#     train_models(feature_engineered_path, models_path, reports_path)

#     # Step 4: Model Evaluation
#     print("\n[4/5] Model Evaluation...")
#     evaluate_model(feature_engineered_path, models_path, reports_path, figures_path)

#     # Step 5: Business Insights Generation
#     print("\n[5/5] Business Insights Generation...")
#     generate_insights(
#         feature_engineered_path,
#         models_path,
#         reports_path,
#         tableau_path,
#         powerbi_path,
#         processed_path
#     )

#     print("\n" + "=" * 60)
#     print("Pipeline executed successfully.")
#     print("All outputs, models, and dashboard datasets are generated.")
#     print("=" * 60)


# if __name__ == "__main__":
#     main()

import os
from dotenv import load_dotenv

from src.data_preprocessing import preprocess_data
from src.feature_engineering import feature_engineering
from src.train_models import train_models
from src.evaluate_models import evaluate_model
from src.generate_insights import generate_insights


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

    print("\n[1/5] Data Preprocessing...")
    preprocess_data(raw_data_path, processed_path, models_path)

    print("\n[2/5] Feature Engineering...")
    feature_engineering(cleaned_data_path, feature_engineered_path)

    print("\n[3/5] Model Training...")
    train_models(feature_engineered_path, models_path, reports_path)

    print("\n[4/5] Model Evaluation...")
    evaluate_model(feature_engineered_path, models_path, reports_path, figures_path)

    print("\n[5/5] Business Insights Generation...")
    generate_insights(
        feature_engineered_path,
        models_path,
        reports_path,
        tableau_path,
        powerbi_path,
        processed_path
    )

    print("\n" + "=" * 60)
    print("Pipeline executed successfully.")
    print("All outputs, models, and dashboard datasets are generated.")
    print("=" * 60)


if __name__ == "__main__":
    main()