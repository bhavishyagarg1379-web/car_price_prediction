"""
app.py
Streamlit app for car price prediction.
"""

import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Car Price Predictor", page_icon="🚗", layout="centered")

@st.cache_resource
def load_model():
    return joblib.load("model.pkl")

st.title("🚗 Car Price Prediction")
st.markdown("Fill in the car details below to get an estimated price (in INR).")

# Load model
try:
    model = load_model()
except FileNotFoundError:
    st.error("❌ model.pkl not found. Run `python train_model.py` first.")
    st.stop()

# Input form
with st.form("car_form"):
    col1, col2 = st.columns(2)

    with col1:
        brand = st.selectbox(
            "Brand",
            ["Toyota", "Honda", "Ford", "BMW", "Mercedes",
             "Audi", "Hyundai", "Kia", "Tesla", "Nissan"],
        )
        fuel_type = st.selectbox("Fuel Type", ["Petrol", "Diesel", "Electric", "Hybrid"])
        transmission = st.selectbox("Transmission", ["Manual", "Automatic"])
        year = st.slider("Year of Manufacture", 2010, 2023, 2018)

    with col2:
        km_driven = st.number_input("KM Driven", min_value=0, max_value=300000, value=40000, step=1000)
        engine_cc = st.selectbox("Engine (cc)", [1000, 1200, 1500, 1800, 2000, 2500, 3000], index=2)
        seats = st.selectbox("Seats", [4, 5, 6, 7], index=1)
        mileage = st.slider("Mileage (km/l)", 8.0, 30.0, 18.0, 0.5)
        owner = st.selectbox("Previous Owners", [1, 2, 3], index=0)

    submit = st.form_submit_button("💰 Predict Price")

if submit:
    input_df = pd.DataFrame([{
        "brand": brand,
        "year": year,
        "km_driven": km_driven,
        "fuel_type": fuel_type,
        "transmission": transmission,
        "owner": owner,
        "engine_cc": engine_cc,
        "seats": seats,
        "mileage": mileage,
    }])

    prediction = model.predict(input_df)[0]

    st.success(f"### Estimated Price: ₹ {prediction:,.0f}")
    st.caption("Note: This is a machine-learning estimate based on synthetic training data.")