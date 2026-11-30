import streamlit as st
import pandas as pd
import joblib



model = joblib.load("models/random_forest_model.pkl")
imputer = joblib.load("models/imputer.pkl")
scaler = joblib.load("models/scaler.pkl")
feature_names = joblib.load("models/feature_names.pkl")


st.set_page_config(
    page_title="Heart Disease Risk Prediction",
    page_icon="❤️",
    layout="wide"
)
st.sidebar.title("📋 About the Project")

st.sidebar.write(
    "This application uses machine learning to predict a heart disease "
    "risk category based on patient information."
)

st.sidebar.info(
    "Educational project only. This prediction should not be used "
    "as a medical diagnosis."
)


st.title("❤️ Heart Disease Risk Prediction System")

st.write(
    "Enter the patient's information below to generate a machine-learning "
    "prediction using the trained Random Forest model."
)

st.caption(
    "This project demonstrates the use of machine learning for heart disease"
    "risk prediction."
)



st.header("Patient Information")
st.write("please enter the following patient details.")


col1, col2 = st.columns(2)


with col1:

    age = st.number_input(
        "Age",
        min_value=1,
        max_value=120,
        value=50
    )

    sex = st.selectbox(
        "Sex",
        options=[0, 1],
        format_func=lambda x: "Female" if x == 0 else "Male"
    )

    cp = st.selectbox(
        "Chest Pain Type",
        options=[1, 2, 3, 4],
        format_func=lambda x: {
            1: "Typical Angina",
            2: "Atypical Angina",
            3: "Non-anginal Pain",
            4: "Asymptomatic"
        }[x]
    )

    trestbps = st.number_input(
        "Resting Blood Pressure (mm Hg)",
        min_value=50,
        max_value=250,
        value=120
    )

    chol = st.number_input(
        "Serum Cholesterol (mg/dl)",
        min_value=50,
        max_value=700,
        value=200
    )

    fbs = st.selectbox(
        "Fasting Blood Sugar > 120 mg/dl",
        options=[0, 1],
        format_func=lambda x: "No" if x == 0 else "Yes"
    )

    restecg = st.selectbox(
        "Resting ECG",
        options=[0, 1, 2]
    )


with col2:

    thalach = st.number_input(
        "Maximum Heart Rate Achieved",
        min_value=50,
        max_value=250,
        value=150
    )

    exang = st.selectbox(
        "Exercise Induced Angina",
        options=[0, 1],
        format_func=lambda x: "No" if x == 0 else "Yes"
    )

    oldpeak = st.number_input(
        "ST Depression (Oldpeak)",
        min_value=0.0,
        max_value=10.0,
        value=1.0,
        step=0.1
    )

    slope = st.selectbox(
        "Slope of Peak Exercise ST Segment",
        options=[1, 2, 3]
    )

    ca = st.selectbox(
        "Number of Major Vessels (0-3)",
        options=[0, 1, 2, 3]
    )

    thal = st.selectbox(
        "Thalassemia",
        options=[3, 6, 7],
        format_func=lambda x: {
            3: "Normal",
            6: "Fixed Defect",
            7: "Reversible Defect"
        }[x]
    )



if st.button("🔍 Predict Heart Disease Risk"):

    # Create input dataframe
    input_data = pd.DataFrame(
        [[
            age,
            sex,
            cp,
            trestbps,
            chol,
            fbs,
            restecg,
            thalach,
            exang,
            oldpeak,
            slope,
            ca,
            thal
        ]],
        columns=feature_names
    )


    input_imputed = imputer.transform(input_data)
    input_scaled = scaler.transform(input_imputed)


    prediction = model.predict(input_scaled)[0]

    probability = model.predict_proba(input_scaled)[0][1]

    st.header("Prediction Result")

    if prediction == 1:

        st.error(
            f"⚠️ The model predicts a higher risk category "
            f"for heart disease ({probability * 100:.2f}% predicted probability)."
        )

    else:

        st.success(
            f"✅ The model predicts a lower risk category "
            f"for heart disease ({probability * 100:.2f}% predicted probability)."
        )

    st.info(
        "This result is a machine-learning prediction and should not be "
        "used as a medical diagnosis. Please consult a qualified healthcare "
        "professional for medical advice."
    )   