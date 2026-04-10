# TIPS ASSIGNMENT (Handling Categorical data)

import pandas as pd
import seaborn as sns 
tips = pd.read_csv('tips.csv')
print(tips.head())     
tips.info()

uniqueinfo = tips.tip.unique()   #the variable name.the column name.unique
uniqueinfo

tips["sex"] = tips.sex.replace({"Male":0,"Female":1})  
tips.head()

import matplotlib.pyplot as plt
# sns.set()
sns.pairplot(tips, height=1.5)
# plt.show();

from sklearn.feature_extraction import DictVectorizer

X_dict = tips.drop(['tip', 'smoker', 'time'], axis=1).to_dict(orient='records')


from sklearn.feature_extraction import DictVectorizer

vec = DictVectorizer(sparse=False, dtype=int)

X_transformed = vec.fit_transform(X_dict)

print(X_transformed)

vec.get_feature_names_out()