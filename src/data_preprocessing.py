import os
import joblib # type: ignore
import numpy as np
import pandas as pd # type: ignore
from sklearn.model_selection import train_test_split # type: ignore
from sklearn.preprocessing import LabelEncoder # type: ignore

def detect_target_column(df):
    possible_targets = [
        "Churn", "churn", "Exited", "exited", "Attrition", "attrition",
        "Customer_Status", "customer_status", "Status", "status"
    ]

    for col in possible_targets:
        if col in df.columns:
            return col

    raise ValueError(f"Target column not found. Available columns: {df.columns.tolist()}")


def preprocess_data(input_path, processed_path, models_path):
    df = pd.read_csv(input_path)

    df = df.drop_duplicates()
    df.columns = df.columns.str.strip()

    # Clean spaces in text columns
    text_cols = df.select_dtypes(include=["object", "string"]).columns
    for col in text_cols:
        df[col] = df[col].str.strip()

    # Convert numeric-like text columns safely
    for col in df.columns:
        if str(df[col].dtype) in ["object", "string"]:
            try:
                df[col] = pd.to_numeric(df[col])
            except:
                pass

    text_cols = df.select_dtypes(include=["object", "string"]).columns
    numeric_cols = df.select_dtypes(include=[np.number]).columns

    # Fill missing values
    for col in text_cols:
        if df[col].isnull().sum() > 0:
            mode_value = df[col].mode()
            if len(mode_value) > 0:
                df[col] = df[col].fillna(mode_value[0])

    for col in numeric_cols:
        if df[col].isnull().sum() > 0:
            df[col] = df[col].fillna(df[col].median())

    target_column = detect_target_column(df)

    label_encoders = {}
    categorical_cols = df.select_dtypes(include=["object", "string"]).columns.tolist()

    if target_column in categorical_cols:
        categorical_cols.remove(target_column)

    for col in categorical_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        label_encoders[col] = le

    if str(df[target_column].dtype) in ["object", "string"]:
        target_encoder = LabelEncoder()
        df[target_column] = target_encoder.fit_transform(df[target_column].astype(str))
        label_encoders[target_column] = target_encoder

    X = df.drop(columns=[target_column])
    y = df[target_column]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    os.makedirs(processed_path, exist_ok=True)
    os.makedirs(models_path, exist_ok=True)

    df.to_csv(os.path.join(processed_path, "cleaned_customer_churn.csv"), index=False)
    X_train.to_csv(os.path.join(processed_path, "X_train.csv"), index=False)
    X_test.to_csv(os.path.join(processed_path, "X_test.csv"), index=False)
    y_train.to_csv(os.path.join(processed_path, "y_train.csv"), index=False)
    y_test.to_csv(os.path.join(processed_path, "y_test.csv"), index=False)

    joblib.dump(label_encoders, os.path.join(models_path, "label_encoders.pkl"))

    print("Data preprocessing completed successfully.")
    print("Target column detected:", target_column)


# if __name__ == "__main__":
#     base_path = r"D:\AI_CUST_RET_SYS"

#     input_path = os.path.join(base_path, "data", "raw", "customer_churn.csv")
#     processed_path = os.path.join(base_path, "data", "processed")
#     models_path = os.path.join(base_path, "models")

#     print("Input path:", input_path)
#     print("File exists:", os.path.exists(input_path))

#     preprocess_data(input_path, processed_path, models_path)

if __name__ == "__main__":
    from dotenv import load_dotenv # type: ignore
    load_dotenv()

    base_path = os.getenv("PROJECT_BASE_PATH", ".")

    input_path = os.path.join(
        base_path,
        os.getenv("RAW_DATA_PATH", "data/raw/customer_churn.csv")
    )
    processed_path = os.path.join(base_path, os.getenv("PROCESSED_DATA_PATH", "data/processed"))
    models_path = os.path.join(base_path, os.getenv("MODELS_PATH", "models"))

    print("Input path:", input_path)
    print("File exists:", os.path.exists(input_path))

    preprocess_data(input_path, processed_path, models_path)