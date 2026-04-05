from flask import Flask, render_template, request
import pandas as pd
import pickle

app = Flask(__name__)

# Load trained model
model = pickle.load(open('LinearRegressionModel.pkl', 'rb'))

# Load dataset (for dropdown values)
car = pd.read_csv('Cleaned_Car_data.csv')


# ---------------- HOME PAGE ----------------
@app.route('/')
def index():
    companies = sorted(car['company'].unique())
    car_models = sorted(car['name'].unique())
    year = sorted(car['year'].unique(), reverse=True)
    fuel_type = car['fuel_type'].unique()

    return render_template('index.html',
                           companies=companies,
                           car_models=car_models,
                           year=year,
                           fuel_type=fuel_type)


# ---------------- PREDICT ROUTE ----------------
@app.route('/predict', methods=['POST'])
def predict():

    company = request.form['company']
    name = request.form['name']
    year = int(request.form['year'])
    kms_driven = int(request.form['kms_driven'])
    fuel_type = request.form['fuel_type']

    # Create dataframe in same format as training
    input_df = pd.DataFrame([[name, company, year, kms_driven, fuel_type]],
                            columns=['name', 'company', 'year', 'kms_driven', 'fuel_type'])

    prediction = model.predict(input_df)
    output = round(prediction[0], 2)

    companies = sorted(car['company'].unique())
    car_models = sorted(car['name'].unique())
    year = sorted(car['year'].unique(), reverse=True)
    fuel_type = car['fuel_type'].unique()

    return render_template('index.html',
                           prediction_text=f"Estimated Car Price is ₹ {output}",
                           companies=companies,
                           car_models=car_models,
                           year=year,
                           fuel_type=fuel_type)


# ---------------- RUN APP ----------------
if __name__ == "__main__":
    app.run(debug=True)