import os
os.environ.pop("SSLKEYLOGFILE", None)

import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

# 1. Create a small synthetic dataset
np.random.seed(42)

num_samples = 20

# X has 2 numeric features, with values between 0 and 100
X = np.random.rand(num_samples, 2) * 100

# True relationship:
# Price = 3 * Feature1 + 2 * Feature2 + noise
true_coeffs = np.array([3.0, 2.0])

noise = np.random.normal(0, 10, size=num_samples)

y = X.dot(true_coeffs) + noise

# 2. Convert to DataFrame for easier viewing
df = pd.DataFrame(X, columns=["Feature1", "Feature2"])
df["Price"] = y

print("Dataset:")
print(df.head())
print()

# 3. Separate features and target
X = df[["Feature1", "Feature2"]]
y = df["Price"]

# 4. Split into training and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.3,
    random_state=42
)

# 5. Create and train the Linear Regression model
model = LinearRegression()

model.fit(X_train, y_train)

# 6. Predict on the test set
y_pred = model.predict(X_test)

# 7. Evaluate the model
r2 = r2_score(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)

print("Coefficients:", model.coef_)
print("Intercept:", model.intercept_)
print(f"R² on test set: {r2:.3f}")
print(f"MSE on test set: {mse:.3f}")
print(f"MAE on test set: {mae:.3f}")