"""
predict.py

Command-line prediction tool for the ChurnGuard project.
"""

from pathlib import Path
import pickle

import pandas as pd

# -------------------------------------------------------
# Project Paths
# -------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "outputs" / "model" / "churn_model.pkl"
COLUMNS_PATH = BASE_DIR / "outputs" / "model" / "feature_columns.pkl"

# -------------------------------------------------------

CATEGORICAL_COLS = [
    "gender",
    "PhoneService",
    "InternetService",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]


def load_model():
    """Load trained model and feature columns."""

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found:\n{MODEL_PATH}\n\nRun train_model.py first."
        )

    if not COLUMNS_PATH.exists():
        raise FileNotFoundError(
            f"Feature column file not found:\n{COLUMNS_PATH}"
        )

    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)

    with open(COLUMNS_PATH, "rb") as f:
        feature_columns = pickle.load(f)

    return model, feature_columns


def ask(prompt, cast=str, choices=None):

    while True:

        value = input(prompt).strip()

        try:
            value = cast(value)
        except ValueError:
            print(f"Please enter a valid {cast.__name__}.")
            continue

        if choices is not None and value not in choices:
            print(f"Choose one of: {choices}")
            continue

        return value


def collect_customer_details():

    print("\nEnter Customer Details\n")

    return {
        "gender": ask(
            "Gender (Male/Female): ",
            str,
            ["Male", "Female"],
        ),

        "SeniorCitizen": ask(
            "Senior Citizen (1/0): ",
            int,
            [0, 1],
        ),

        "tenure": ask(
            "Tenure (months): ",
            int,
        ),

        "PhoneService": ask(
            "Phone Service (Yes/No): ",
            str,
            ["Yes", "No"],
        ),

        "InternetService": ask(
            "Internet Service (DSL/Fiber optic/No): ",
            str,
            ["DSL", "Fiber optic", "No"],
        ),

        "Contract": ask(
            "Contract (Month-to-month/One year/Two year): ",
            str,
            ["Month-to-month", "One year", "Two year"],
        ),

        "PaperlessBilling": ask(
            "Paperless Billing (Yes/No): ",
            str,
            ["Yes", "No"],
        ),

        "PaymentMethod": ask(
            "Payment Method: ",
            str,
        ),

        "MonthlyCharges": ask(
            "Monthly Charges: ",
            float,
        ),

        "TotalCharges": ask(
            "Total Charges: ",
            float,
        ),
    }


def build_model_input(customer, feature_columns):

    row = pd.DataFrame(
        [[0.0] * len(feature_columns)],
        columns=feature_columns,
    )

    numeric = [
        "SeniorCitizen",
        "tenure",
        "MonthlyCharges",
        "TotalCharges",
    ]

    for col in numeric:
        if col in row.columns:
            row.at[0, col] = customer[col]

    for col in CATEGORICAL_COLS:

        dummy = f"{col}_{customer[col]}"

        if dummy in row.columns:
            row.at[0, dummy] = 1

    return row


def main():

    print("Loading trained model...")

    model, feature_columns = load_model()

    customer = collect_customer_details()

    model_input = build_model_input(
        customer,
        feature_columns,
    )

    prediction = model.predict(model_input)[0]

    probability = model.predict_proba(model_input)[0][1]

    print("\n" + "=" * 50)
    print(f"Churn Probability : {probability:.2%}")

    if prediction == 1:
        print("Prediction : Customer is likely to CHURN.")
    else:
        print("Prediction : Customer is likely to STAY.")

    print("=" * 50)


if __name__ == "__main__":
    main()