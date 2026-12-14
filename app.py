import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Diabetes Risk Predictor", page_icon="🩺")

@st.cache_resource
def load_files():
    model = joblib.load("diabetes_model.joblib")
    scaler = joblib.load("scaler.joblib")
    cols = joblib.load("feature_names.joblib")
    return model, scaler, cols

model, scaler, cols = load_files()

st.title("Diabetes Risk Predictor")
st.write("Enter the patient's measurements and click Predict.")
st.warning("Learning project only. This is not medical advice.")

c1, c2 = st.columns(2)
with c1:
    preg = st.number_input("Pregnancies", 0, 20, 1)
    glucose = st.number_input("Glucose (mg/dL)", 40, 250, 120)
    bp = st.number_input("Blood pressure (mm Hg)", 20, 140, 70)
    skin = st.number_input("Skin thickness (mm)", 5, 100, 25)
with c2:
    insulin = st.number_input("Insulin (mu U/ml)", 10, 900, 100)
    bmi = st.number_input("BMI", 10.0, 70.0, 28.5)
    dpf = st.number_input("Diabetes pedigree function", 0.05, 2.5, 0.5)
    age = st.number_input("Age", 18, 100, 33)

if st.button("Predict"):
    data = pd.DataFrame(
        [[preg, glucose, bp, skin, insulin, bmi, dpf, age]],
        columns=cols,
    )
    scaled = scaler.transform(data)
    pred = model.predict(scaled)[0]
    prob = model.predict_proba(scaled)[0][1]

    if pred == 1:
        st.error("Higher risk of diabetes")
    else:
        st.success("Lower risk of diabetes")
    st.write(f"Estimated probability: **{prob * 100:.1f}%**")
    st.progress(float(prob))
