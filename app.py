import streamlit as st
import pandas as pd
import joblib

model = joblib.load("KNN_heart.pkl")
scaler = joblib.load("scaler.pkl")
expected_columns = joblib.load("colums.pkl")

st.title("Heart stroke Prediction By Gaurav❤️! 🚀")
st.markdown("Provide the following details")

age =st.slider("Age",18,100,40)
sex = st.selectbox("SEX",["M","F"])
chest_pain = st.selectbox("Chest pain Type",["ATA","NAP","TA","ASY"])
resting_bp = st.number_input("Resting Blood Pressure (mm Hg)",80,200,120)
cholesterol = st.number_input("Cholesterol (mg/dl)", 100,600,200)
fasting_bs = st.selectbox("Fasting Blood Suger > 120 mg/dl",[0,1])
resting_ecg = st.selectbox("resting ECG"  ,["Normal","ST","LVH"])
max_hr = st.slider("Max Heart Rate",60,220,150)
exercise_anginia = st.selectbox("Exercise_Induced Angina" , ["Y","N"])
oldpeak =st.slider("oldpeak (ST Depression)",0.0 , 6.0,1.0)
st_slope =st.selectbox("ST Sloipe",["Up","Flat","Down"])


if st.button("Predict"):
    input_dict = {
        'Age': age,
        'RestingBP': resting_bp,
        'Cholesterol': cholesterol,
        'FastingBS': fasting_bs,
        'MaxHR': max_hr,
        'Oldpeak': oldpeak,
        'Sex_M': 1 if sex == 'M' else 0,
        'ChestPainType_ATA': 1 if chest_pain == 'ATA' else 0,
        'ChestPainType_NAP': 1 if chest_pain == 'NAP' else 0,
        'ChestPainType_TA': 1 if chest_pain == 'TA' else 0,
        'RestingECG_Normal': 1 if resting_ecg == 'Normal' else 0,
        'RestingECG_ST': 1 if resting_ecg == 'ST' else 0,
        'ExerciseAngina_Y': 1 if exercise_anginia == 'Y' else 0,
        'ST_Slope_Flat': 1 if st_slope == 'Flat' else 0,
        'ST_Slope_Up': 1 if st_slope == 'Up' else 0
    }

    # Convert dict to DataFrame
    input_df = pd.DataFrame([input_dict])

    # Add any missing columns (if model trained on more columns)
    for col in expected_columns:
        if col not in input_df.columns:
            input_df[col] = 0

    # Ensure correct column order
    input_df = input_df[expected_columns]

    # Scale input
    input_scaled = scaler.transform(input_df)

    # Predict
    prediction = model.predict(input_scaled)[0]

    # Show result
    if prediction == 1:
        st.error("⚠️ You may have heart disease. Please consult a doctor.")
    else:
        st.success("✅ You are unlikely to have heart disease. Stay healthy!")
