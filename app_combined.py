import streamlit as st
import joblib
import pandas as pd
import plotly.graph_objects as go

st.set_page_config(page_title="Dementia Risk Estimator", page_icon="🧠", layout="centered")
st.title("🧠 Dementia Risk Estimator")
st.markdown("Choose Stage 1 (simple features) or Stage 2 (MMSE/CDR enhanced) for dementia risk prediction.")

# Choose mode
mode = st.selectbox("Select Mode", ["Stage 1: Simple Features", "Stage 2: MMSE/CDR Enhanced"])

# Load encoders
gender_encoder = joblib.load("gender_encoder.pkl")

# Stage 1 model
if mode == "Stage 1: Simple Features":
    model = joblib.load("stage1_reduced_model.pkl")
    st.markdown("Using basic features: Age, Gender, nWBV, ASF, eTIV.")

# Stage 2 model
else:
    mmse_model = joblib.load("mmse_model.pkl")
    cdr_model = joblib.load("cdr_model.pkl")
    model = joblib.load("stage2_model.pkl")
    st.markdown("Predicting MMSE & CDR internally and using them for better dementia classification.")

# Common user inputs
age = st.slider("Age", 50, 100, 75)
gender = st.selectbox("Gender", ["M", "F"])
etiv = st.number_input("Estimated Total Intracranial Volume (eTIV)", 1000, 2000, 1500)
nwbv = st.slider("Normalized Whole Brain Volume (nWBV)", 0.6, 0.9, 0.75)
asf = st.slider("Atlas Scaling Factor (ASF)", 0.8, 1.6, 1.0)

# Prepare input
input_df = pd.DataFrame({
    "Age": [age],
    "M/F": [gender_encoder.transform([gender])[0]],
    "eTIV": [etiv],
    "nWBV": [nwbv],
    "ASF": [asf],
})

# Stage 2 adds MMSE & CDR prediction
if mode == "Stage 2: MMSE/CDR Enhanced":
    mmse_pred = mmse_model.predict(input_df)[0]
    cdr_pred = cdr_model.predict(input_df)[0]
    input_df["MMSE_pred"] = mmse_pred
    input_df["CDR_pred"] = cdr_pred

# Predict button
if st.button("🔍 Predict Dementia Risk"):
    prob = model.predict_proba(input_df)[0][1]
    prediction = "🟥 Demented" if prob > 0.5 else "🟩 Nondemented"
    
    st.subheader(f"Prediction: {prediction}")
    st.write(f"**Risk Probability:** {prob*100:.2f}%")
    
    if mode == "Stage 2: MMSE/CDR Enhanced":
        st.write(f"**Predicted MMSE:** {mmse_pred:.2f}")
        st.write(f"**Predicted CDR:** {cdr_pred:.2f}")

    # Visual Risk Meter
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=prob * 100,
        title={"text": "Dementia Risk (%)"},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": "red" if prob > 0.5 else "green"},
            "steps": [
                {"range": [0, 30], "color": "lightgreen"},
                {"range": [30, 60], "color": "yellow"},
                {"range": [60, 100], "color": "lightcoral"},
            ],
        },
    ))
    st.plotly_chart(fig, use_container_width=True)
