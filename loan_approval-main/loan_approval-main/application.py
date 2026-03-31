from flask import Flask, request, render_template
import pickle
import numpy as np
import pandas as pd

app = Flask(__name__)

# Load the scaler and model from pickle files
scaler = pickle.load(open("Model/scalerr.pkl", "rb"))
model = pickle.load(open("Model/log_reg.pkl", "rb"))

@app.route('/')
def index():
    return render_template('home.html')

@app.route('/predictdata', methods=['POST'])
def predict_datapoint():
    if request.method == 'POST':
        # Retrieve and process form data
        no_of_dependents = int(request.form.get("no_of_dependents"))
        education = int(request.form.get("education"))
        self_employed = int(request.form.get("self_employed"))
        income_annum = float(request.form.get("income_annum"))
        loan_amount = float(request.form.get("loan_amount"))
        # Model was trained with loan_term in years (e.g. 8, 12, 20); form sends months
        loan_term_months = float(request.form.get("loan_term"))
        loan_term = loan_term_months / 12.0
        cibil_score = float(request.form.get("cibil_score"))
        residential_assets_value = float(request.form.get("residential_assets_value"))
        commercial_assets_value = float(request.form.get("commercial_assets_value"))
        luxury_assets_value = float(request.form.get("luxury_assets_value"))
        bank_asset_value = float(request.form.get("bank_asset_value"))

        # Prepare data for prediction
        new_data = pd.DataFrame([[no_of_dependents, education, self_employed, income_annum,
                                  loan_amount, loan_term, cibil_score,
                                  residential_assets_value, commercial_assets_value,
                                  luxury_assets_value, bank_asset_value]],
                                columns=['no_of_dependents', 'education', 'self_employed', 'income_annum',
                                         'loan_amount', 'loan_term', 'cibil_score',
                                         'residential_assets_value', 'commercial_assets_value',
                                         'luxury_assets_value', 'bank_asset_value'])

        # Scale and predict
        new_data_scaled = scaler.transform(new_data)
        prediction = model.predict(new_data_scaled)

        result = 'Approved' if prediction[0] == 1 else 'Rejected'

        reasons = []
        if prediction[0] == 0:
            total_assets = residential_assets_value + commercial_assets_value + luxury_assets_value + bank_asset_value
            dti = loan_amount / income_annum if income_annum > 0 else 0
            monthly_payment = loan_amount / loan_term_months if loan_term_months > 0 else loan_amount
            monthly_income = income_annum / 12.0 if income_annum > 0 else 0

            if cibil_score < 650:
                reasons.append("Low CIBIL score compared to typical approved customers.")
            if dti >= 5:
                reasons.append("Requested loan amount is high relative to declared annual income.")
            if total_assets < loan_amount * 0.5:
                reasons.append("Total declared assets are low compared to the requested loan amount.")
            if monthly_income > 0 and monthly_payment / monthly_income >= 0.5:
                reasons.append("Estimated EMI is high compared to monthly income.")
            if education == 0:
                reasons.append("Non‑graduate profile slightly lowers the model's eligibility score.")
            if self_employed == 1:
                reasons.append("Self‑employed profile is assessed as higher risk by the model.")
            if not reasons:
                reasons.append("Overall risk score from the model is above the approval threshold.")

        return render_template('single_prediction.html', result=result, reasons=reasons)

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0")
