import json
import pandas as pd
import streamlit as st

from constants import CATEGORY_LEVELS_PATH, FEATURE_IMPORTANCE_PATH
from model_utils import load_model

st.set_page_config(page_title="Churn Predictor", layout="wide")

st.title("Customer Churn Predictor")
st.write("Predict churn risk and show the top drivers based on model importance.")

model = load_model()

with open(CATEGORY_LEVELS_PATH, "r", encoding="utf-8") as f:
    levels = json.load(f)

col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox("Gender", levels["gender"])
    SeniorCitizen = st.selectbox("SeniorCitizen", levels["SeniorCitizen"])
    Partner = st.selectbox("Partner", levels["Partner"])
    Dependents = st.selectbox("Dependents", levels["Dependents"])
    PhoneService = st.selectbox("PhoneService", levels["PhoneService"])
    MultipleLines = st.selectbox("MultipleLines", levels["MultipleLines"])
    InternetService = st.selectbox("InternetService", levels["InternetService"])
    OnlineSecurity = st.selectbox("OnlineSecurity", levels["OnlineSecurity"])
    OnlineBackup = st.selectbox("OnlineBackup", levels["OnlineBackup"])

with col2:
    DeviceProtection = st.selectbox("DeviceProtection", levels["DeviceProtection"])
    TechSupport = st.selectbox("TechSupport", levels["TechSupport"])
    StreamingTV = st.selectbox("StreamingTV", levels["StreamingTV"])
    StreamingMovies = st.selectbox("StreamingMovies", levels["StreamingMovies"])
    Contract = st.selectbox("Contract", levels["Contract"])
    PaperlessBilling = st.selectbox("PaperlessBilling", levels["PaperlessBilling"])
    PaymentMethod = st.selectbox("PaymentMethod", levels["PaymentMethod"])

st.subheader("Numeric Features")
tenure = st.slider("Tenure (months)", 0, 72, 12)
MonthlyCharges = st.slider("Monthly Charges", 0.0, 150.0, 70.0)
TotalCharges = st.slider("Total Charges", 0.0, 10000.0, 2500.0)

if st.button("Predict"):
    payload = {
        "gender": gender,
        "SeniorCitizen": SeniorCitizen,
        "Partner": Partner,
        "Dependents": Dependents,
        "tenure": tenure,
        "PhoneService": PhoneService,
        "MultipleLines": MultipleLines,
        "InternetService": InternetService,
        "OnlineSecurity": OnlineSecurity,
        "OnlineBackup": OnlineBackup,
        "DeviceProtection": DeviceProtection,
        "TechSupport": TechSupport,
        "StreamingTV": StreamingTV,
        "StreamingMovies": StreamingMovies,
        "Contract": Contract,
        "PaperlessBilling": PaperlessBilling,
        "PaymentMethod": PaymentMethod,
        "MonthlyCharges": MonthlyCharges,
        "TotalCharges": TotalCharges,
    }

    df = pd.DataFrame([payload])
    proba = float(model.predict_proba(df)[:, 1][0])
    st.metric("Churn Probability", f"{proba:.2%}")

    st.subheader("Top Model Drivers (Global)")
    if FEATURE_IMPORTANCE_PATH.exists():
        imp = pd.read_csv(FEATURE_IMPORTANCE_PATH).head(12)
        st.bar_chart(imp.set_index("feature"))
    else:
        st.info("Feature importance not found. Train the model first.")
