import seaborn as sns 
iris = sns.load_dataset('iris')
iris.head()     #data exploratiion 
iris.info()

print(iris.shape)
# iris.species.unique()    #data exploration 
uniqueinfo = iris.species.unique()   #the variable name.the column name.unique
uniqueinfo

iris["species"] = iris.species.replace({"setosa":0,"versicolor":1,"virginica":2})  #preprocessing : (encoding each unique element in 
# the column 'species' by replacing each with a number)
iris.head()

import matplotlib.pyplot as plt
# sns.set()
sns.pairplot(iris, height=1.5)
# plt.show();

X_iris = iris.drop('species', axis=1)  #the value of X_iris is now the whole dataset excluding the 'species' column
X_iris.shape

y_iris = iris['species']   #the value of y_iris is the 'speciece column'
y_iris.shape

from sklearn.model_selection import train_test_split
Xtrain, Xtest, ytrain, ytest = train_test_split(X_iris, y_iris, random_state=1, train_size=0.8)
Xtrain.shape

from sklearn.naive_bayes import GaussianNB # 1. choose training algorithm  (model class)
model = GaussianNB() # 2. instantiate model
model.fit(Xtrain, ytrain) # 3. fit model to data

pred = model.predict(Xtest) # 4. predict on new data
print("Predicted \n", pred)
print("Original label \n", ytest.values)


from sklearn.metrics import accuracy_score
accuracy_score(ytest, pred)
print(accuracy_score(ytest, pred))