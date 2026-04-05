import pandas as pd
import pickle
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import make_column_transformer
from sklearn.pipeline import make_pipeline

# Load dataset
car = pd.read_csv('Cleaned_Car_data.csv')

# Remove extreme prices (optional but recommended)
car = car[car['Price'] < 6e6]

X = car[['name','company','year','kms_driven','fuel_type']]
y = car['Price']

# One-hot encoding
ohe = OneHotEncoder(handle_unknown='ignore')

column_trans = make_column_transformer(
    (ohe, ['name','company','fuel_type']),
    remainder='passthrough'
)

model = LinearRegression()

pipe = make_pipeline(column_trans, model)

pipe.fit(X, y)

# Save model
pickle.dump(pipe, open('LinearRegressionModel.pkl','wb'))

print("Model saved successfully!")