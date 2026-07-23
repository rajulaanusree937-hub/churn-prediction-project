"""
app.py

A small Streamlit web app wrapping the trained churn model, so anyone
(not just someone comfortable with a terminal) can enter a customer's
details in a form and get an instant prediction.

Run with:  streamlit run app.py
(requires train_model.py to have been run at least once already, so
outputs/model/churn_model.pkl exists)
"""

import pickle

import pandas as pd
import streamlit as st

MODEL_PATH = "outputs/model/churn_model.pkl"
COLUMNS_PATH = "outputs/model/feature_columns.pkl"

CATEGORICAL_COLS = [
    "gender",
    "PhoneService",
    "InternetService",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]


@st.cache_resource
def load_model():
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    with open(COLUMNS_PATH, "rb") as f:
        feature_columns = pickle.load(f)
    return model, feature_columns


def build_model_input(customer: dict, feature_columns: list) -> pd.DataFrame:
    """Same explicit-encoding approach as src/predict.py — see that file
    for why we don't call pd.get_dummies() on a single row."""
    row = pd.DataFrame([[0.0] * len(feature_columns)], columns=feature_columns)

    numeric_fields = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
    for field in numeric_fields:
        if field in row.columns:
            row.at[0, field] = customer[field]

    for col in CATEGORICAL_COLS:
        dummy_col = f"{col}_{customer[col]}"
        if dummy_col in row.columns:
            row.at[0, dummy_col] = 1

    return row


st.set_page_config(page_title="ChurnGuard — Customer Risk Predictor", page_icon="📉")
st.title("📉 ChurnGuard: Customer Churn Risk Predictor")
st.write(
    "Enter a customer's account details below to estimate their likelihood "
    "of cancelling their subscription."
)

try:
    model, feature_columns = load_model()
except FileNotFoundError:
    st.error(
        "No trained model found. Run `python src/train_model.py` first "
        "to generate outputs/model/churn_model.pkl, then reload this page."
    )
    st.stop()

col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox("Gender", ["Male", "Female"])
    senior_citizen = st.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Yes" if x else "No")
    tenure = st.slider("Tenure (months)", 0, 72, 12)
    phone_service = st.selectbox("Phone Service", ["Yes", "No"])
    internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])

with col2:
    contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
    paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
    payment_method = st.selectbox(
        "Payment Method",
        ["Electronic check", "Mailed check", "Bank transfer", "Credit card"],
    )
    monthly_charges = st.number_input("Monthly Charges ($)", min_value=0.0, value=65.0, step=1.0)
    total_charges = st.number_input("Total Charges ($)", min_value=0.0, value=800.0, step=1.0)

if st.button("Predict Churn Risk", type="primary"):
    customer = {
        "gender": gender,
        "SeniorCitizen": senior_citizen,
        "tenure": tenure,
        "PhoneService": phone_service,
        "InternetService": internet_service,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
    }

    model_input = build_model_input(customer, feature_columns)
    probability = model.predict_proba(model_input)[0][1]
    prediction = model.predict(model_input)[0]

    st.metric("Churn Probability", f"{probability:.1%}")

    if prediction == 1:
        st.error("⚠️ This customer is likely to CHURN.")
    else:
        st.success("✅ This customer is likely to STAY.")
