#  CAR PRICE PREDICTION

import numpy as np # linear algebra
import pandas as pd 
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.linear_model import Lasso 
from sklearn import metrics 
from sklearn.metrics import r2_score

#  DATA EXTRACTION/EXPLORATION
data = pd.read_csv('car_details.csv')
print(data.head())
print("Data Information:" )
data.info()

# Checking distribution of categorical data
print(data.fuel.value_counts())
print(data.seller_type.value_counts())
print(data.transmission.value_counts())
print(data.owner.value_counts())


# Encoding and handling the categorical data
data.replace({'fuel':{'Petrol':0,'Diesel':1,'CNG':2, 'LPG':3, 'Electric':4}},inplace=True)
data.replace({'seller_type':{'Dealer':0,'Individual':1, 'Trustmark Dealer':2}},inplace=True)
data.replace({'transmission':{'Manual':0,'Automatic':1}},inplace=True)
data.replace({'owner':{'First Owner':0,'Second Owner':1,'Third Owner':2, 'Fourth & Above Owner':3, 'Test Drive Car':4}},inplace=True)
print(data.head(20))


# DATA PRE-PROCESSING
uniqueinfo = data.selling_price.unique()   
uniqueinfo


# sns.set()
sns.pairplot(data, height=1.5)
# plt.show();

# Features
X = data.drop(columns=['name', 'selling_price',])
X.shape
print(X.shape)

# Target vector
Y = data['selling_price']   
Y.shape
print(Y.shape)

# Training 80% and Testing 20%
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, random_state=1, train_size=0.8)
X_train.shape
Y_train.shape
print(X_train.shape)
print(Y_train.shape)

# Feature Scaling
from sklearn.preprocessing import StandardScaler
scalar = StandardScaler()
X_train_scaled = scalar.fit_transform(X_train)
X_test_scaled = scalar.transform(X_test)

# Instance of the model class and Fit the model to your data.
model = LinearRegression()
model.fit(X_train_scaled, Y_train)

# Model prediction on new data
print("New label")
test_pred = model.predict(X_test_scaled) 
print("Predicted \n", test_pred)
print("Original label \n", Y.values)

# Manual validation to verify the model claimed accuracy
validation=X.copy()
validation["Label"]= Y
print(validation.tail(21))

# R-Squared Score
r2_test = r2_score(Y_test, test_pred)
print(f"R-squared: {r2_test}")


#  MODEL DEPLOYMENT
# Export
import joblib
joblib.dump(model, 'car_model.pkl') 
joblib.dump(scalar, 'car_scaler.pkl')
print("Deployment files 'car_model.pkl' and 'car_scaler.pkl' are ready!")


import pandas as pd
import joblib
# Load the saved model and scaler
model = joblib.load('car_model.pkl')
scaler = joblib.load('car_scaler.pkl')

# New applicant data
new_features = {
    "year": 2022,
    "km_driven": 15000, 
    "fuel": 1,          # Diesel
    "seller_type": 0,   # Dealer
    "transmission": 1,  # Automatic
    "owner": 0          # First Owner
}

# Convert to DataFrame
new_data = pd.DataFrame([new_features])

# Scaling the data
new_data_scaled = scaler.transform(new_data)

# Prediction on price
price_prediction = model.predict(new_data_scaled)[0]

print(f"Car Prediction Results:")
print(f"Predicted Car Price: ${price_prediction:,.2f}")
if price_prediction < 0:
    print(f"Car value is too low")