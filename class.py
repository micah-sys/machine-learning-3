import numpy as np #Purpose: Numerical computations and array manipulation.
import pandas as pd #Purpose: Data manipulation and analysis.
import matplotlib #Purpose: Data visualization.
import matplotlib.pyplot as plt  # library, which provides a collection of functions for creating various 
import sklearn     
# print(sklearn.__version__)
# print(np.__version__)

rng = np.random.RandomState(42)
x = 10 * rng.rand(50)
y = 2 * x - 1 + rng.randn(50)
plt.scatter(x, y);
# plt.show()
# print(x)
# print(y)

#3. Arrange data into a features matrix and target vector.
X = x[:, np.newaxis]                #the : means select all element from this axis and np.newaxis means adds a new axis, increasing the dimensionality 
X.shape
# print(X.shape)

# 1. import the model class for the training
from sklearn.linear_model import LinearRegression

# 2. Create an instance of the model class
model = LinearRegression(fit_intercept=True)

# 4. Fit the model to your data.
model.fit(X, y)
#These two parameters represent the slope and intercept of the simple linear fit to the data. 
print(model.coef_)
print(model.intercept_)

# 5. Predict labels for unknown data.
xfit = np.linspace(-1, 11)
Xfit = xfit[:, np.newaxis]
yfit = model.predict(Xfit)

# Finally, let’s visualize the results by plotting first the raw data, and then this model fit
plt.scatter(x, y)
plt.plot(xfit, yfit);
# plt.show()