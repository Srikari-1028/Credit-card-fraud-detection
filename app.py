import streamlit as st
import joblib
import pandas as pd

model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")

st.title("💳 Credit Card Fraud Detection")

# Inputs
time = st.number_input("Transaction Time (seconds)", value=75000.0)
amount = st.number_input("Transaction Amount", value=100.0)
failed_logins = st.number_input("Failed Login Attempts (last 24h)", min_value=0)
password_changes = st.number_input("Password Changes (last 7 days)", min_value=0)
transactions_24h = st.number_input("Transactions in last 24h", min_value=0)
is_international = st.selectbox("International Transaction?", [0, 1])
new_device = st.selectbox("New Device?", [0, 1])

if st.button("Predict"):

    input_data = pd.DataFrame([[
        time, amount,
        failed_logins,
        password_changes,
        transactions_24h,
        is_international,
        new_device
    ]], columns=[
        'Time', 'Amount',
        'failed_logins',
        'password_changes',
        'transactions_24h',
        'is_international',
        'new_device'
    ])

    input_scaled = scaler.transform(input_data)
    prob = model.predict_proba(input_scaled)[0][1]

    st.write(f"Fraud Probability: {prob:.2f}")

    if prob > 0.5:
        st.error("🚨 Fraud Transaction Detected!")
    else:
        st.success("✅ Legitimate Transaction")
