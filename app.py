import streamlit as st
import numpy as np
import pickle
import os 


current_dir = os.path.dirname(os.path.abspath(__file__))

# Load model
model_path = os.path.join(current_dir, "logistic_model.pkl")
model = pickle.load(open(model_path, "rb"))

scaler = pickle.load(open("scaler.pkl", "rb"))

st.title("Diabetes Prediction App")

preg = st.number_input("Pregnancies")
glucose = st.number_input("Glucose")
bp = st.number_input("Blood Pressure")
skin = st.number_input("Skin Thickness")
insulin = st.number_input("Insulin")
bmi = st.number_input("BMI")
dpf = st.number_input("Diabetes Pedigree Function")
age = st.number_input("Age")

if st.button("Predict"):
    data = np.array([[preg, glucose, bp, skin, insulin, bmi, dpf, age]])
    data = scaler.transform(data)
    
    result = model.predict(data)
    
    if result == 1:
        st.error("High Risk of Diabetes")
    else:
        st.success("Low Risk of Diabetes")

import joblib

model = joblib.load("logistic_model.pkl") 

