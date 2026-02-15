import streamlit as st
import pickle
import pandas as pd

# Load trained model
with open("fraud_model.pkl", "rb") as f:
    rf_model = pickle.load(f)

st.set_page_config(page_title="Bank Fraud Detection", layout="centered")

st.title("🏦 Digital Payment Fraud Detection System")
st.write("Real-Time Fraud Risk Scoring Engine")

st.markdown("---")

st.subheader("Enter Transaction Details")

feature_names = rf_model.feature_names_in_

input_data = {}

for feature in feature_names:
    input_data[feature] = st.number_input(f"{feature}", value=0.0)

if st.button("Check Fraud"):

    input_df = pd.DataFrame([input_data])

    probability = rf_model.predict_proba(input_df)[:, 1][0]
    risk_score = probability * 100

    if risk_score < 30:
        st.success("🟢 LOW RISK - Transaction Approved")
    elif risk_score < 70:
        st.warning("🟡 MEDIUM RISK - Manual Review Required")
    else:
        st.error("🔴 HIGH RISK - FRAUD ALERT 🚨")

    st.metric("Fraud Probability", f"{probability:.4f}")
    st.metric("Risk Score", f"{risk_score:.2f} / 100")