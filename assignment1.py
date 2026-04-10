# TIPS ASSIGNMENT

import pandas as pd
import seaborn as sns 
tips = sns.load_dataset('tips')
print(tips.head())     #data exploration 
tips.info()

uniqueinfo = tips.tip.unique()   #the variable name.the column name.unique
uniqueinfo

tips["sex"] = tips.sex.replace({"Male":0,"Female":1})  
tips.head()

import matplotlib.pyplot as plt
# sns.set()
sns.pairplot(tips, height=1.5)
# plt.show();

X_tips = tips.drop(['tip', 'day', 'time'], axis=1)
X_tips = X_tips.drop('smoker', axis=1)
X_tips.shape
# print(X_tips.shape)

y_tips = tips['tip']   
y_tips.shape
# print(y_tips.shape)

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X_tips, y_tips, random_state=1, train_size=0.8)
X_train.shape
y_train.shape
print(X_train.shape)
print(y_train.shape)

# import the model class for the training
from sklearn.linear_model import LinearRegression
# Create an instance of the model class
model = LinearRegression()
# Fit the model to your data.
model.fit(X_tips, y_tips)


pred = model.predict(X_tips) # 4. predict on new data
print("Predicted \n", pred)
print("Original label \n", y_tips.values)

pre_tips=X_tips.copy()
pre_tips["Label"]= y_tips
print(pre_tips.tail(4))

from sklearn.metrics import mean_absolute_error

mae = mean_absolute_error(y_tips, pred)
print(f"Mean Absolute Error: {mae}")

from sklearn.metrics import r2_score

r2 = r2_score(y_tips, pred)
print(f"R-squared: {r2}")
