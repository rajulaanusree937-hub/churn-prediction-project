"""
data_cleaning.py

Single source of truth for cleaning the raw ChurnGuard dataset.
"""

from pathlib import Path
import re

import numpy as np
import pandas as pd

# Base project directory
BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = BASE_DIR / "data" / "churnguard_data.csv"

RAW_COLUMNS_DROPPED = ["customerID"]

VALID_CONTRACTS = [
    "Month-to-month",
    "One year",
    "Two year",
]

VALID_INTERNET = [
    "DSL",
    "Fiber optic",
    "No",
]


def _clean_contract(value: str) -> str:
    """Normalize Contract values."""
    if pd.isna(value):
        return np.nan

    v = re.sub(r"[\s\-_]+", "", str(value).strip().lower())

    if "month" in v:
        return "Month-to-month"

    if "one" in v or v in ("1year", "1yr", "1"):
        return "One year"

    if "two" in v or v in ("2year", "2yr", "2"):
        return "Two year"

    return value


def _clean_internet_service(value: str) -> str:
    """Normalize InternetService values."""
    if pd.isna(value):
        return np.nan

    v = re.sub(r"[\s\-_]+", "", str(value).strip().lower())

    if v == "dsl":
        return "DSL"

    if "fib" in v:
        return "Fiber optic"

    if v in (
        "no",
        "none",
        "na",
        "nointernet",
        "nointernetservice",
    ):
        return "No"

    return value


def load_and_clean_data(csv_path=None) -> pd.DataFrame:
    """
    Load and clean the churn dataset.
    """

    if csv_path is None:
        csv_path = DEFAULT_DATA_PATH

    csv_path = Path(csv_path)

    if not csv_path.exists():
        raise FileNotFoundError(
            f"\nDataset not found:\n{csv_path}\n"
            "Place churnguard_data.csv inside the data folder."
        )

    df = pd.read_csv(
        csv_path,
        keep_default_na=False,
        na_values=[""],
    )

    # Drop unwanted columns
    df = df.drop(
        columns=[c for c in RAW_COLUMNS_DROPPED if c in df.columns]
    )

    # Remove duplicates
    df = df.drop_duplicates()

    # Strip spaces
    df["gender"] = df["gender"].str.strip()
    df["PaymentMethod"] = df["PaymentMethod"].str.strip()

    # Standardize Yes/No columns
    for col in [
        "Churn",
        "PhoneService",
        "PaperlessBilling",
    ]:
        df[col] = df[col].str.strip().str.title()

    # Clean categories
    df["Contract"] = df["Contract"].apply(_clean_contract)
    df["InternetService"] = df["InternetService"].apply(
        _clean_internet_service
    )

    # Numeric conversion
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"],
        errors="coerce",
    )

    # Remove invalid rows
    df = df[df["tenure"] > 0]
    df = df[
        (df["MonthlyCharges"] >= 10)
        & (df["MonthlyCharges"] <= 200)
    ]

    # Fill missing values
    df["MonthlyCharges"] = df["MonthlyCharges"].fillna(
        df["MonthlyCharges"].mean()
    )

    df["TotalCharges"] = df["TotalCharges"].fillna(
        df["TotalCharges"].mean()
    )

    df["tenure"] = (
        df["tenure"]
        .fillna(df["tenure"].median())
        .astype(int)
    )

    df.reset_index(drop=True, inplace=True)

    return df


if __name__ == "__main__":

    cleaned = load_and_clean_data()

    print("Dataset loaded successfully.")
    print("Shape:", cleaned.shape)

    print("\nMissing Values:")
    print(cleaned.isnull().sum())

    print("\nContract Values:")
    print(cleaned["Contract"].unique())

    print("\nInternetService Values:")
    print(cleaned["InternetService"].unique())