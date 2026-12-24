
import streamlit as st
import pandas as pd
import joblib

# Load trained model
artifact = joblib.load("gold_price_model.pkl")
model = artifact["model"]
features = artifact["features"]

# Page configuration
st.set_page_config(
    page_title="Gold Price Prediction",
    page_icon="🪙",
    layout="centered"
)

# Application heading
st.title("🪙 Gold Price Prediction")
st.write(
    "A Machine Learning application that predicts "
    "the next available gold-price observation."
)

st.divider()

# Input section
st.subheader("Enter Gold Market Information")

with st.form("prediction_form"):

    col1, col2 = st.columns(2)

    with col1:
        price = st.number_input("Current Price", value=50000.0)
        open_price = st.number_input("Opening Price", value=49900.0)
        high = st.number_input("Highest Price", value=50100.0)
        low = st.number_input("Lowest Price", value=49800.0)
        volume = st.number_input("Volume", value=3000.0)
        chg = st.number_input("Change (%)", value=0.5)
        daily_change = st.number_input("Daily Change", value=100.0)

    with col2:
        lag_1 = st.number_input("Lag 1", value=49900.0)
        lag_2 = st.number_input("Lag 2", value=49800.0)
        lag_3 = st.number_input("Lag 3", value=49700.0)
        ma_7 = st.number_input("7-period Moving Average", value=49850.0)
        ma_30 = st.number_input("30-period Moving Average", value=49700.0)
        prev_daily_change = st.number_input(
            "Previous Daily Change", value=50.0
        )

    submit = st.form_submit_button("Predict Gold Price")

# Prediction section
if submit:

    input_data = pd.DataFrame([{
        "Price": price,
        "Open": open_price,
        "High": high,
        "Low": low,
        "Volume": volume,
        "Chg%": chg,
        "Daily_Change": daily_change,
        "Lag_1": lag_1,
        "Lag_2": lag_2,
        "Lag_3": lag_3,
        "MA_7": ma_7,
        "MA_30": ma_30,
        "Prev_Daily_Change": prev_daily_change
    }])

    input_data = input_data[features]

    prediction = model.predict(input_data)[0]

    st.divider()
    st.subheader("Prediction Result")

    st.metric(
        label="Predicted Next Gold Price",
        value=f"₹{prediction:,.2f}"
    )

    difference = prediction - price

    st.write(f"Difference from current price: ₹{difference:,.2f}")

    st.caption(
        "This is an estimated prediction, not a guaranteed market price."
    )
