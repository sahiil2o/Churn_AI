import json
import os
import pandas as pd
from pathlib import Path
from constants import DATA_URL, RAW_CSV_PATH, RAW_XLSX_PATH, DATA_DIR, CATEGORY_LEVELS_PATH, EXAMPLE_INPUT_PATH

TARGET_COL = "Churn"

COLUMN_MAP = {
    "CustomerID": "customerID",
    "Gender": "gender",
    "Senior Citizen": "SeniorCitizen",
    "Partner": "Partner",
    "Dependents": "Dependents",
    "Tenure Months": "tenure",
    "Phone Service": "PhoneService",
    "Multiple Lines": "MultipleLines",
    "Internet Service": "InternetService",
    "Online Security": "OnlineSecurity",
    "Online Backup": "OnlineBackup",
    "Device Protection": "DeviceProtection",
    "Tech Support": "TechSupport",
    "Streaming TV": "StreamingTV",
    "Streaming Movies": "StreamingMovies",
    "Contract": "Contract",
    "Paperless Billing": "PaperlessBilling",
    "Payment Method": "PaymentMethod",
    "Monthly Charges": "MonthlyCharges",
    "Total Charges": "TotalCharges",
    "Churn Label": "Churn",
}

CATEGORICAL_COLS = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

NUMERIC_COLS = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
]

DROP_COLS = ["customerID"]


def download_data() -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if RAW_CSV_PATH.exists():
        return RAW_CSV_PATH
    if RAW_XLSX_PATH.exists():
        df = pd.read_excel(RAW_XLSX_PATH)
        df.to_csv(RAW_CSV_PATH, index=False)
        return RAW_CSV_PATH

    # Allow a user-provided local path to avoid SSL/network issues.
    local_override = os.getenv("TELCO_CHURN_CSV")
    if local_override:
        local_path = Path(local_override)
        if local_path.exists():
            if local_path.suffix.lower() in {".xlsx", ".xls"}:
                df = pd.read_excel(local_path)
            else:
                df = pd.read_csv(local_path)
            df.to_csv(RAW_CSV_PATH, index=False)
            return RAW_CSV_PATH

    try:
        df = pd.read_csv(DATA_URL)
        df.to_csv(RAW_CSV_PATH, index=False)
        return RAW_CSV_PATH
    except Exception as exc:
        msg = (
            "Failed to download dataset from DATA_URL. "
            "Set TELCO_CHURN_CSV to a local CSV path and rerun, "
            "or manually place the dataset at ./data/telco_churn.csv. "
            f"Original error: {exc}"
        )
        raise RuntimeError(msg) from exc


def load_data() -> pd.DataFrame:
    download_data()
    df = pd.read_csv(RAW_CSV_PATH)
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "Churn" not in df.columns and "Churn Label" in df.columns:
        df = df.rename(columns=COLUMN_MAP)
    elif "customerID" not in df.columns and "CustomerID" in df.columns:
        df = df.rename(columns=COLUMN_MAP)

    # Keep only the columns we need if the dataset has extras.
    keep_cols = set(CATEGORICAL_COLS + NUMERIC_COLS + [TARGET_COL, "customerID"])
    df = df[[c for c in df.columns if c in keep_cols]]

    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["SeniorCitizen"] = df["SeniorCitizen"].astype(str)
    df[TARGET_COL] = df[TARGET_COL].map({"Yes": 1, "No": 0})
    return df


def save_category_levels(df: pd.DataFrame) -> None:
    levels = {}
    for col in CATEGORICAL_COLS:
        levels[col] = sorted(df[col].dropna().astype(str).unique().tolist())
    CATEGORY_LEVELS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(CATEGORY_LEVELS_PATH, "w", encoding="utf-8") as f:
        json.dump(levels, f, indent=2)


def save_example_input(df: pd.DataFrame) -> None:
    example = df.drop(columns=[TARGET_COL]).iloc[0].to_dict()
    EXAMPLE_INPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(EXAMPLE_INPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(example, f, indent=2)
