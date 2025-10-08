import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import plotly.graph_objects as go

# --- Paths ---
MODEL_DIR = r"D:\Projects\TNS_CapstoneProject2\models"

# --- Load Models ---
models = {
    "Decision Tree": joblib.load(os.path.join(MODEL_DIR, "DecisionTree.pkl")),
    "Random Forest": joblib.load(os.path.join(MODEL_DIR, "RandomForest.pkl")),
    "Logistic Regression": joblib.load(os.path.join(MODEL_DIR, "LogisticRegression.pkl")),
    "SVM": joblib.load(os.path.join(MODEL_DIR, "SVC.pkl")),
}

# --- Load Scaler ---
scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))

# --- Feature columns ---
feature_cols = [
    "age", "sex", "chest_pain_type", "resting_blood_pressure", "cholesterol",
    "fasting_blood_sugar", "resting_ecg", "max_heart_rate", "exercise_induced_angina",
    "st_depression", "st_slope", "num_major_vessels", "thalassemia"
]

# --- Streamlit Page Config ---
st.set_page_config(page_title="Heart Disease Predictor", layout="wide", page_icon="💓")

# --- App Header ---
st.markdown(
    "<h1 style='text-align:center; color:red;'>💓 Heart Disease Prediction System</h1>",
    unsafe_allow_html=True
)
st.write("Predict heart disease risk using machine learning models with visual feedback.")

# --- Input Mode Tabs ---
tab1, tab2 = st.tabs(["📁 Upload CSV File", "🧍 Manual Input"])

# --- CSV Upload Tab ---
with tab1:
    uploaded_file = st.file_uploader("Upload your CSV file", type=["csv"])
    if uploaded_file is not None:
        data = pd.read_csv(uploaded_file)
        st.subheader("Uploaded Data Preview")
        st.dataframe(data.head())

        model_choice_csv = st.selectbox("Select Model", list(models.keys()), key="csv_model")
        model_csv = models[model_choice_csv]

        if st.button("Predict CSV Data"):
            try:
                # Check missing columns
                missing_cols = [c for c in feature_cols if c not in data.columns]
                if missing_cols:
                    st.error(f"Missing columns: {missing_cols}")
                    st.stop()

                X = data[feature_cols].copy()
                scaled_X = scaler.transform(X)
                predictions = model_csv.predict(scaled_X)
                try:
                    probabilities = model_csv.predict_proba(scaled_X)[:, 1]
                except:
                    probabilities = np.zeros(len(predictions))

                data["Prediction"] = predictions
                data["Confidence"] = probabilities

                st.success("✅ Prediction completed!")

                # --- Display results like manual input ---
                st.markdown("### Patient-wise Heart Disease Risk")
                for i, row in data.iterrows():
                    col1, col2 = st.columns([1, 3])
                    with col1:
                        st.write(f"Patient {i+1}")
                    with col2:
                        pred = row["Prediction"]
                        proba = row["Confidence"] * 100
                        color = "red" if pred == 1 else "green"
                        st.markdown(f"**Risk:** {'High' if pred==1 else 'Low'} ({proba:.1f}%)")
                        fig_gauge = go.Figure(go.Indicator(
                            mode="gauge+number",
                            value=proba,
                            domain={'x': [0, 1], 'y': [0, 1]},
                            title={'text': ""},
                            gauge={'axis': {'range': [0, 100]},
                                   'bar': {'color': color}}
                        ))
                        st.plotly_chart(fig_gauge, use_container_width=True)

                # --- Download predictions ---
                csv = data.to_csv(index=False).encode("utf-8")
                st.download_button("Download Predictions", csv, "predictions.csv", "text/csv")

            except Exception as e:
                st.error(f"Prediction failed: {e}")

# --- Manual Input Tab ---
with tab2:
    st.subheader("Enter Patient Medical Details")
    col1, col2, col3 = st.columns(3)
    with col1:
        age = st.number_input("Age", 20, 100, 50)
        sex = st.selectbox("Sex", [0, 1], format_func=lambda x: "Female" if x == 0 else "Male")
        chest_pain_type = st.slider("Chest Pain Type (0–3)", 0, 3, 1)
        resting_blood_pressure = st.number_input("Resting BP (mm Hg)", 80, 200, 120)
        cholesterol = st.number_input("Cholesterol (mg/dl)", 100, 600, 200)
    with col2:
        fasting_blood_sugar = st.selectbox("Fasting Blood Sugar > 120 mg/dl?", [0, 1])
        resting_ecg = st.slider("Rest ECG (0–2)", 0, 2, 1)
        max_heart_rate = st.number_input("Max HR Achieved", 60, 220, 150)
        exercise_induced_angina = st.selectbox("Exercise Induced Angina", [0, 1])
    with col3:
        st_depression = st.number_input("ST Depression (oldpeak)", 0.0, 6.0, 1.0)
        st_slope = st.slider("ST Slope (0–2)", 0, 2, 1)
        num_major_vessels = st.slider("Num Major Vessels (0–3)", 0, 3, 0)
        thalassemia = st.slider("Thalassemia (1–3)", 1, 3, 2)

    model_choice_manual = st.selectbox("Select Model", list(models.keys()), key="manual_model")
    model_manual = models[model_choice_manual]

    if st.button("Predict Manual Input"):
        try:
            input_df = pd.DataFrame([[age, sex, chest_pain_type, resting_blood_pressure, cholesterol,
                                      fasting_blood_sugar, resting_ecg, max_heart_rate,
                                      exercise_induced_angina, st_depression, st_slope,
                                      num_major_vessels, thalassemia]],
                                    columns=feature_cols)
            scaled_input = scaler.transform(input_df)
            pred = model_manual.predict(scaled_input)[0]
            try:
                proba = model_manual.predict_proba(scaled_input)[0][pred]
            except:
                proba = None

            st.markdown("---")
            # Gauge chart for risk
            if proba is not None:
                fig_gauge = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=proba*100,
                    domain={'x': [0, 1], 'y': [0, 1]},
                    title={'text': "Heart Disease Risk (%)"},
                    gauge={'axis': {'range': [0, 100]},
                           'bar': {'color': "red" if pred==1 else "green"}}
                ))
                st.plotly_chart(fig_gauge)

            if pred == 1:
                st.error("⚠️ High risk of Heart Disease detected!")
            else:
                st.success("✅ No Heart Disease detected!")

        except Exception as e:
            st.error(f"Prediction failed: {e}")
