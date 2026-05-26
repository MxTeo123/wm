import os
os.environ.pop("SSLKEYLOGFILE", None)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

# 1. Create a synthetic non-linear dataset
np.random.seed(42)

num_samples = 30

# Single feature between 0 and 10
X = np.linspace(0, 10, num_samples).reshape(-1, 1)

# True relationship:
# y = 2 * X^2 - 3 * X + noise
y_true = 2 * (X ** 2) - 3 * X

noise = np.random.normal(0, 3, size=(num_samples, 1))

y = (y_true + noise).flatten()

# 2. Convert to DataFrame
df = pd.DataFrame({
    "Feature": X.flatten(),
    "Target": y
})

print("Dataset:")
print(df.head())
print()

# 3. Separate features and target
X = df[["Feature"]]
y = df["Target"]

# 4. Split into train/test
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.3,
    random_state=42
)

# 5. Transform features to polynomial
poly_degree = 2

poly = PolynomialFeatures(degree=poly_degree, include_bias=False)

X_train_poly = poly.fit_transform(X_train)
X_test_poly = poly.transform(X_test)

# 6. Train Linear Regression on polynomial features
model = LinearRegression()

model.fit(X_train_poly, y_train)

# 7. Predict
y_pred = model.predict(X_test_poly)

# 8. Evaluate
r2 = r2_score(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)

print("Polynomial Degree:", poly_degree)
print("Feature names:", poly.get_feature_names_out(["Feature"]))
print("Coefficients:", model.coef_)
print("Intercept:", model.intercept_)
print(f"R² on test set: {r2:.3f}")
print(f"MSE on test set: {mse:.3f}")
print(f"MAE on test set: {mae:.3f}")

# 9. Plot result
X_plot = np.linspace(0, 10, 200).reshape(-1, 1)
X_plot_poly = poly.transform(X_plot)
y_plot = model.predict(X_plot_poly)

plt.figure(figsize=(8, 5))
plt.scatter(X, y, label="Data points")
plt.plot(X_plot, y_plot, label="Polynomial fit")
plt.xlabel("Feature")
plt.ylabel("Target")
plt.title("Polynomial Regression")
plt.legend()
plt.tight_layout()
plt.savefig("polynomial_regression.png")
plt.show()