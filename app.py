import streamlit as st
import pickle
import numpy as np
import pandas as pd

# Load model and columns
model = pickle.load(open("model.pkl", "rb"))
columns = pickle.load(open("columns.pkl", "rb"))

st.set_page_config(page_title="Insurance Cost Predictor", layout="centered")

st.title("🏥 Medical Insurance Cost Predictor")
st.write("Enter details below to estimate insurance charges.")

# User Inputs
age = st.slider("Age", 18, 100, 25)
bmi = st.number_input("BMI", 10.0, 50.0, 25.0)
children = st.number_input("Number of Children", 0, 5, 0)

sex = st.selectbox("Sex", ["male", "female"])
smoker = st.selectbox("Smoker", ["yes", "no"])
region = st.selectbox("Region", ["northwest", "northeast", "southwest", "southeast"])

# Create input dictionary
input_dict = {
    "age": age,
    "bmi": bmi,
    "children": children,
    "sex_male": 1 if sex == "male" else 0,
    "smoker_yes": 1 if smoker == "yes" else 0,
    "region_northwest": 1 if region == "northwest" else 0,
    "region_southeast": 1 if region == "southeast" else 0,
    "region_southwest": 1 if region == "southwest" else 0
}

# Convert to dataframe
input_df = pd.DataFrame([input_dict])

# Ensure column order matches training
input_df = input_df.reindex(columns=columns, fill_value=0)

if st.button("Predict Insurance Cost"):
    prediction = model.predict(input_df)
    st.success(f"Estimated Insurance Cost: ₹ {prediction[0]:,.2f}")
