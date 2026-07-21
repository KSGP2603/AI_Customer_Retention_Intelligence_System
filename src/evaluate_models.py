import os
import joblib # type: ignore
import pandas as pd # type: ignore
import numpy as np 
import matplotlib.pyplot as plt # type: ignore
import seaborn as sns # type: ignore

from sklearn.model_selection import train_test_split # type: ignore
from sklearn.metrics import ( # type: ignore
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    roc_curve
)


def detect_target_column(df):
    possible_targets = [
        "Churn", "churn", "Exited", "exited", "Attrition", "attrition",
        "Customer_Status", "customer_status", "Status", "status"
    ]

    for col in possible_targets:
        if col in df.columns:
            return col

    raise ValueError(f"Target column not found. Available columns: {df.columns.tolist()}")


def evaluate_model(input_path, models_path, reports_path, figures_path):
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

    best_model = joblib.load(os.path.join(models_path, "best_model.pkl"))
    scaler = joblib.load(os.path.join(models_path, "scaler.pkl"))

    model_name = type(best_model).__name__
    print("Loaded model:", model_name)

    if model_name == "LogisticRegression":
        X_test_input = scaler.transform(X_test)
    else:
        X_test_input = X_test

    y_pred = best_model.predict(X_test_input)

    if hasattr(best_model, "predict_proba"):
        y_prob = best_model.predict_proba(X_test_input)[:, 1]
    else:
        y_prob = None

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    if y_prob is not None:
        roc_auc = roc_auc_score(y_test, y_prob)
    else:
        roc_auc = np.nan

    metrics_df = pd.DataFrame({
        "Metric": ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"],
        "Value": [accuracy, precision, recall, f1, roc_auc]
    })

    os.makedirs(reports_path, exist_ok=True)
    os.makedirs(figures_path, exist_ok=True)

    metrics_df.to_csv(os.path.join(reports_path, "final_model_evaluation.csv"), index=False)

    predictions_df = X_test.copy()
    predictions_df["Actual"] = y_test.values
    predictions_df["Predicted"] = y_pred

    if y_prob is not None:
        predictions_df["Churn_Probability"] = y_prob

    predictions_df.to_csv(os.path.join(reports_path, "churn_predictions.csv"), index=False)

    print("\nEvaluation Metrics:")
    print(metrics_df)
    print("\nClassification Report:\n")
    print(classification_report(y_test, y_pred))

    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(os.path.join(figures_path, "confusion_matrix.png"))
    plt.show()

    if y_prob is not None:
        fpr, tpr, _ = roc_curve(y_test, y_prob)

        plt.figure(figsize=(6, 4))
        plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.4f}")
        plt.plot([0, 1], [0, 1], linestyle="--")
        plt.title("ROC Curve")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(figures_path, "roc_curve.png"))
        plt.show()

    print("\nModel evaluation completed successfully.")
    print("Saved files:")
    print("- final_model_evaluation.csv")
    print("- churn_predictions.csv")
    print("- confusion_matrix.png")
    if y_prob is not None:
        print("- roc_curve.png")

    return metrics_df, predictions_df


# if __name__ == "__main__":
#     base_path = r"D:\AI_CUST_RET_SYS"

#     input_path = os.path.join(base_path, "data", "processed", "feature_engineered_data.csv")
#     models_path = os.path.join(base_path, "models")
#     reports_path = os.path.join(base_path, "outputs", "reports")
#     figures_path = os.path.join(base_path, "outputs", "figures")

#     print("Input path:", input_path)
#     print("File exists:", os.path.exists(input_path))

#     evaluate_model(input_path, models_path, reports_path, figures_path)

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
    figures_path = os.path.join(base_path, os.getenv("FIGURES_PATH", "outputs/figures"))

    print("Input path:", input_path)
    print("File exists:", os.path.exists(input_path))

    evaluate_model(input_path, models_path, reports_path, figures_path)