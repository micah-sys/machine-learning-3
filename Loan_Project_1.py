# LOAN APPROVAL MODEL 

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
#Setting plot style
# sns.set(style="whitegrid")


# DATA EXTRACTION/EXPLORATION
df = pd.read_csv('loan_approval.csv')
print(df.head())
print("Data Information:" )
df.info()
# df.describe()

# DATA PRE-PROCESSING
uniqueinfo = df.loan_approved.unique()   
uniqueinfo


import matplotlib.pyplot as plt
# sns.set()
sns.pairplot(df, height=1.5)
# plt.show();

features = df.drop(['name', 'city', 'loan_approved'], axis=1)
features.shape
print(features.shape)

target = df['loan_approved']   
target.shape
print(target.shape)

from sklearn.model_selection import train_test_split
features_train, features_test, target_train, target_test = train_test_split(features, target, random_state=1, train_size=0.8)
features_train.shape
target_train.shape
print(features_train.shape)
print(target_train.shape)

# Feature Scaling
from sklearn.preprocessing import StandardScaler
scalar = StandardScaler()
features_train = scalar.fit_transform(features_train)
features_test = scalar.transform(features_test)

from sklearn.naive_bayes import GaussianNB 
model = GaussianNB() 
model.fit(features, target) 
GaussianNB()

# Model prediction on new data
pred = model.predict(features) 
print("Predicted \n", pred)
print("Original label \n", target.values)

# Model prediction accuracy score
from sklearn.metrics import accuracy_score
accuracy_score(target, pred)
print(accuracy_score(target, pred))

#  Manual validation to verify the model claimed accuracy
pre_df=features.copy()
pre_df["Label"]= target
print(pre_df.head(20))

#  MODEL DEPLOYMENT
# Export
import joblib
joblib.dump(model, 'loan_model.pkl')
joblib.dump(scalar, 'loan_scaler.pkl')

print("Deployment files 'loan_model.pkl' and 'loan_scaler.pkl' are ready!")


import pandas as pd
import joblib

# Load the saved model and scaler
model = joblib.load('loan_model.pkl')
scaler = joblib.load('loan_scaler.pkl')

# New applicant data
new_features = {
    "income": 75000,
    "credit_score": 680,
    "loan_amount": 25000,
    "years_employed": 5,
    "points": 12
}

# Convert to DataFrame
new_df = pd.DataFrame([new_features])

# Scale the data using the training-time scaler
new_df_scaled = scaler.transform(new_df)

# Prediction
pred = model.predict(new_df_scaled)[0]
probability = model.predict_proba(new_df_scaled)[0][1] 

print(f" Your Loan Approval Result is: ")
if pred == 1:
    print(f"APPROVED (Confidence: {probability:.2%})")
else:
    print(f"REJECTED (Confidence: {(1-probability):.2%})")