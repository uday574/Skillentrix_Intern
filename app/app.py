from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)

# Load trained model
model = joblib.load("../models/churn_model.pkl")


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():

    # Create input dictionary
    data = {
        "SeniorCitizen": int(request.form["SeniorCitizen"]),
        "tenure": int(request.form["tenure"]),
        "MonthlyCharges": float(request.form["MonthlyCharges"]),
        "TotalCharges": float(request.form["TotalCharges"]),

        "gender": request.form["gender"],
        "Partner": request.form["Partner"],
        "Dependents": request.form["Dependents"],
        "PhoneService": request.form["PhoneService"],
        "MultipleLines": request.form["MultipleLines"],
        "InternetService": request.form["InternetService"],
        "OnlineSecurity": request.form["OnlineSecurity"],
        "OnlineBackup": request.form["OnlineBackup"],
        "DeviceProtection": request.form["DeviceProtection"],
        "TechSupport": request.form["TechSupport"],
        "StreamingTV": request.form["StreamingTV"],
        "StreamingMovies": request.form["StreamingMovies"],
        "Contract": request.form["Contract"],
        "PaperlessBilling": request.form["PaperlessBilling"],
        "PaymentMethod": request.form["PaymentMethod"]
    }

    # Convert to DataFrame
    df = pd.DataFrame([data])

    # One-hot encode
    df = pd.get_dummies(df)

    # Required columns (same order as training)
    columns = [
        'SeniorCitizen',
        'tenure',
        'MonthlyCharges',
        'TotalCharges',
        'gender_Male',
        'Partner_Yes',
        'Dependents_Yes',
        'PhoneService_Yes',
        'MultipleLines_No phone service',
        'MultipleLines_Yes',
        'InternetService_Fiber optic',
        'InternetService_No',
        'OnlineSecurity_No internet service',
        'OnlineSecurity_Yes',
        'OnlineBackup_No internet service',
        'OnlineBackup_Yes',
        'DeviceProtection_No internet service',
        'DeviceProtection_Yes',
        'TechSupport_No internet service',
        'TechSupport_Yes',
        'StreamingTV_No internet service',
        'StreamingTV_Yes',
        'StreamingMovies_No internet service',
        'StreamingMovies_Yes',
        'Contract_One year',
        'Contract_Two year',
        'PaperlessBilling_Yes',
        'PaymentMethod_Credit card (automatic)',
        'PaymentMethod_Electronic check',
        'PaymentMethod_Mailed check'
    ]

    # Add missing columns
    for col in columns:
        if col not in df.columns:
            df[col] = 0

    # Arrange columns
    df = df[columns]

    # Predict
    prediction = model.predict(df)[0]

    if prediction == 1:
        result = "Customer Will Churn"
    else:
        result = "Customer Will Not Churn"

    return render_template("index.html", prediction=result)


if __name__ == "__main__":
    app.run(debug=True)