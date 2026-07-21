import os
import pandas as pd # type: ignore
import numpy as np


def add_feature_engineering(df):
    df = df.copy()

    columns_lower_map = {col.lower(): col for col in df.columns}

    tenure_col = columns_lower_map.get("tenure")
    monthly_charges_col = columns_lower_map.get("monthlycharges")
    total_charges_col = columns_lower_map.get("totalcharges")

    # Tenure group
    if tenure_col:
        df["tenure_group"] = pd.cut(
            df[tenure_col],
            bins=[0, 12, 24, 48, 72],
            labels=["0-12", "13-24", "25-48", "49-72"],
            include_lowest=True
        )
        df["tenure_group"] = df["tenure_group"].astype("category").cat.codes

    # Monthly charges to tenure ratio
    if monthly_charges_col and tenure_col:
        df["monthlycharge_tenure_ratio"] = df[monthly_charges_col] / (df[tenure_col] + 1)

    # Total charges to tenure ratio
    if total_charges_col and tenure_col:
        df["totalcharge_tenure_ratio"] = df[total_charges_col] / (df[tenure_col] + 1)

    # Customer value score
    if monthly_charges_col and tenure_col:
        df["customer_value_score"] = df[monthly_charges_col] * df[tenure_col]

    return df


def feature_engineering(input_path, output_path):
    df = pd.read_csv(input_path)

    df_fe = add_feature_engineering(df)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df_fe.to_csv(output_path, index=False)

    print("Feature engineering completed successfully.")
    print("Input shape :", df.shape)
    print("Output shape:", df_fe.shape)
    print("Saved to    :", output_path)


# if __name__ == "__main__":
#     base_path = r"D:\AI_CUST_RET_SYS"

#     input_path = os.path.join(base_path, "data", "processed", "cleaned_customer_churn.csv")
#     output_path = os.path.join(base_path, "data", "processed", "feature_engineered_data.csv")

#     print("Input path:", input_path)
#     print("File exists:", os.path.exists(input_path))

#     feature_engineering(input_path, output_path)

if __name__ == "__main__":
    from dotenv import load_dotenv # type: ignore
    load_dotenv()

    base_path = os.getenv("PROJECT_BASE_PATH", ".")

    input_path = os.path.join(
        base_path,
        os.getenv("PROCESSED_DATA_PATH", "data/processed"),
        "cleaned_customer_churn.csv"
    )
    output_path = os.path.join(
        base_path,
        os.getenv("PROCESSED_DATA_PATH", "data/processed"),
        "feature_engineered_data.csv"
    )

    print("Input path:", input_path)
    print("File exists:", os.path.exists(input_path))

    feature_engineering(input_path, output_path)