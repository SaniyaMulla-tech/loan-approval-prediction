
import pickle
import pandas as pd
from flask import Flask, render_template, request

app = Flask(__name__)

# Load trained ML model
with open('decision_tree_model.pkl', 'rb') as file:
    model = pickle.load(file)

# Load categorical encoder
with open('decision_tree_encoder.pkl', 'rb') as file:
    encoder = pickle.load(file)

cat_cols = [
    'person_gender',
    'person_education',
    'person_home_ownership',
    'loan_intent',
    'previous_loan_defaults_on_file'
]

feature_cols = [
    'person_age',
    'person_gender',
    'person_education',
    'person_income',
    'person_emp_exp',
    'person_home_ownership',
    'loan_amnt',
    'loan_intent',
    'loan_int_rate',
    'loan_percent_income',
    'cb_person_cred_hist_length',
    'credit_score',
    'previous_loan_defaults_on_file'
]

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = {
            'person_age': float(request.form['person_age']),
            'person_gender': request.form['person_gender'],
            'person_education': request.form['person_education'],
            'person_income': float(request.form['person_income']),
            'person_emp_exp': int(request.form['person_emp_exp']),
            'person_home_ownership': request.form['person_home_ownership'],
            'loan_amnt': float(request.form['loan_amnt']),
            'loan_intent': request.form['loan_intent'],
            'loan_int_rate': float(request.form['loan_int_rate']),
            'loan_percent_income': float(request.form['loan_percent_income']),
            'cb_person_cred_hist_length': float(request.form['cb_person_cred_hist_length']),
            'credit_score': int(request.form['credit_score']),
            'previous_loan_defaults_on_file': request.form['previous_loan_defaults_on_file']
        }

        input_df = pd.DataFrame([data], columns=feature_cols)

        input_df[cat_cols] = encoder.transform(input_df[cat_cols])

        prediction = model.predict(input_df)[0]

        result = 'Loan Approved' if prediction == 1 else 'Loan Rejected'

        return render_template('index.html', prediction=result)

    except Exception as e:
        return render_template('index.html', prediction=f'Error: {e}')

if __name__ == '__main__':
    app.run()
a
