import streamlit as st
import numpy as np
import joblib

model = joblib.load("model.pkl")
poly = joblib.load("poly.pkl")

st.title("Vehicle Mileage Prediction")

cyl = st.number_input("Cylinders")
disp = st.number_input("Displacement")
hp = st.number_input("Horsepower")
wt = st.number_input("Weight")
acc = st.number_input("Acceleration")
year = st.number_input("Model Year")

if st.button("Predict Mileage"):

    data = np.array([[cyl, disp, hp, wt, acc, year]])

    data_poly = poly.transform(data)

    pred = model.predict(data_poly)

    st.write("Predicted MPG:", pred[0])