import os
import joblib # type: ignore
import pandas as pd # type: ignore

from sklearn.model_selection import train_test_split # type: ignore
from sklearn.preprocessing import StandardScaler # type: ignore
from sklearn.metrics import accuracy_score # type: ignore

from sklearn.linear_model import LogisticRegression # type: ignore
from sklearn.ensemble import RandomForestClassifier # type: ignore

from xgboost import XGBClassifier # type: ignore
from lightgbm import LGBMClassifier # type: ignore
from catboost import CatBoostClassifier # type: ignore


def detect_target_column(df):
    possible_targets = [
        "Churn", "churn", "Exited", "exited", "Attrition", "attrition",
        "Customer_Status", "customer_status", "Status", "status"
    ]

    for col in possible_targets:
        if col in df.columns:
            return col

    raise ValueError(f"Target column not found. Available columns: {df.columns.tolist()}")


def train_models(input_path, models_path, reports_path):
    df = pd.read_csv(input_path)

    target_column = detect_target_column(df)

    X = df.drop(columns=[target_column])
    y = df[target_column]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
        "XGBoost": XGBClassifier(eval_metric="logloss", random_state=42),
        "LightGBM": LGBMClassifier(random_state=42),
        "CatBoost": CatBoostClassifier(verbose=0, random_state=42)
    }

    results = []
    trained_models = {}

    for name, model in models.items():
        print(f"Training {name}...")

        if name == "Logistic Regression":
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
        else:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

        accuracy = accuracy_score(y_test, y_pred)

        results.append({
            "Model": name,
            "Accuracy": accuracy
        })

        trained_models[name] = model
        print(f"{name} Accuracy: {accuracy:.4f}")

    results_df = pd.DataFrame(results).sort_values(by="Accuracy", ascending=False).reset_index(drop=True)

    best_model_name = results_df.iloc[0]["Model"]
    best_model = trained_models[best_model_name]

    os.makedirs(models_path, exist_ok=True)
    os.makedirs(reports_path, exist_ok=True)

    joblib.dump(best_model, os.path.join(models_path, "best_model.pkl"))
    joblib.dump(scaler, os.path.join(models_path, "scaler.pkl"))
    joblib.dump(X.columns.tolist(), os.path.join(models_path, "feature_columns.pkl"))

    results_df.to_csv(os.path.join(reports_path, "model_metrics.csv"), index=False)

    print("\nModel training completed successfully.")
    print("Best model:", best_model_name)
    print("Saved files:")
    print("- best_model.pkl")
    print("- scaler.pkl")
    print("- feature_columns.pkl")
    print("- model_metrics.csv")

    return results_df, best_model_name


# if __name__ == "__main__":
#     base_path = r"D:\AI_CUST_RET_SYS"

#     input_path = os.path.join(base_path, "data", "processed", "feature_engineered_data.csv")
#     models_path = os.path.join(base_path, "models")
#     reports_path = os.path.join(base_path, "outputs", "reports")

#     print("Input path:", input_path)
#     print("File exists:", os.path.exists(input_path))

#     train_models(input_path, models_path, reports_path)

if __name__ == "__main__":
    from dotenv import load_dotenv # type: ignore
    load_dotenv()

    base_path = os.getenv("PROJECT_BASE_PATH", ".")

    input_path = os.path.join(base_path, os.getenv("PROCESSED_DATA_PATH", "data/processed"), "feature_engineered_data.csv")
    models_path = os.path.join(base_path, os.getenv("MODELS_PATH", "models"))
    reports_path = os.path.join(base_path, os.getenv("REPORTS_PATH", "outputs/reports"))

    print("Input path:", input_path)
    print("File exists:", os.path.exists(input_path))

    train_models(input_path, models_path, reports_path) 