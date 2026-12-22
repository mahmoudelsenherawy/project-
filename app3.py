
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Customer Churn Prediction")

st.title("Customer Churn Prediction")
st.write("Predict whether a customer will leave the company.")

model = joblib.load("customer_churn_pipeline.joblib")

st.header("Customer Information")

gender = st.selectbox("Gender", ["Male", "Female"])
senior = st.selectbox("Senior Citizen", [0, 1])
partner = st.selectbox("Partner", ["Yes", "No"])
dependents = st.selectbox("Dependents", ["Yes", "No"])

tenure = st.number_input("Tenure", min_value=0, value=12)

phone = st.selectbox("Phone Service", ["Yes", "No"])
internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])

contract = st.selectbox(
    "Contract",
    ["Month-to-month", "One year", "Two year"]
)

payment = st.selectbox(
    "Payment Method",
    [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)"
    ]
)

monthly = st.number_input("Monthly Charges", min_value=0.0, value=70.0)
total = st.number_input("Total Charges", min_value=0.0, value=840.0)

if st.button("Predict"):

    data = pd.DataFrame([{
        "gender": gender,
        "SeniorCitizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone,
        "MultipleLines": "No phone service" if phone == "No" else "No",
        "InternetService": internet,
        "OnlineSecurity": "No internet service" if internet == "No" else "No",
        "OnlineBackup": "No internet service" if internet == "No" else "No",
        "DeviceProtection": "No internet service" if internet == "No" else "No",
        "TechSupport": "No internet service" if internet == "No" else "No",
        "StreamingTV": "No internet service" if internet == "No" else "No",
        "StreamingMovies": "No internet service" if internet == "No" else "No",
        "Contract": contract,
        "PaperlessBilling": "Yes",
        "PaymentMethod": payment,
        "MonthlyCharges": monthly,
        "TotalCharges": total
    }])

    prediction = model.predict(data)[0]
    probability = model.predict_proba(data)[0][1]

    st.subheader("Prediction Result")

    st.write("Churn Probability:", round(probability * 100, 2), "%")

    if prediction == 1:
        st.error("Customer Will Churn")
    else:
        st.success("Customer Will Stay")
