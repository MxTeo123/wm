import os
os.environ.pop("SSLKEYLOGFILE", None)

import numpy as np
import pandas as pd

from sklearn.linear_model import Ridge, Lasso
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

# 1. Create a synthetic dataset
np.random.seed(42)

num_samples = 30

# X1 and X2 are correlated
X1 = np.random.rand(num_samples) * 10
X2 = X1 + np.random.rand(num_samples) * 2

# X3 is less relevant
X3 = np.random.rand(num_samples) * 10

# True relationship:
# y = 3 * X1 + 1.5 * X2 + noise
# X3 does not really affect y
y = 3 * X1 + 1.5 * X2 + np.random.normal(0, 5, size=num_samples)

df = pd.DataFrame({
    "X1": X1,
    "X2": X2,
    "X3": X3,
    "Target": y
})

print("Dataset:")
print(df.head())
print()

# 2. Split into features and target
X = df[["X1", "X2", "X3"]]
y = df["Target"]

# 3. Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.3,
    random_state=42
)

# 4. Ridge model
ridge_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Ridge(alpha=1.0))
])

ridge_pipeline.fit(X_train, y_train)

y_pred_ridge = ridge_pipeline.predict(X_test)

r2_ridge = r2_score(y_test, y_pred_ridge)
mse_ridge = mean_squared_error(y_test, y_pred_ridge)
mae_ridge = mean_absolute_error(y_test, y_pred_ridge)

# 5. Lasso model
lasso_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Lasso(alpha=0.1, max_iter=10000))
])

lasso_pipeline.fit(X_train, y_train)

y_pred_lasso = lasso_pipeline.predict(X_test)

r2_lasso = r2_score(y_test, y_pred_lasso)
mse_lasso = mean_squared_error(y_test, y_pred_lasso)
mae_lasso = mean_absolute_error(y_test, y_pred_lasso)

# 6. Extract coefficients
ridge_model = ridge_pipeline.named_steps["model"]
lasso_model = lasso_pipeline.named_steps["model"]

print("True Relationship: y = 3*X1 + 1.5*X2 + noise")
print()

print("Ridge Coefficients:")
for feature, coef in zip(X.columns, ridge_model.coef_):
    print(f"{feature}: {coef:.3f}")

print("Ridge Intercept:", ridge_model.intercept_)
print(f"Ridge R²: {r2_ridge:.3f}, MSE: {mse_ridge:.3f}, MAE: {mae_ridge:.3f}")
print()

print("Lasso Coefficients:")
for feature, coef in zip(X.columns, lasso_model.coef_):
    print(f"{feature}: {coef:.3f}")

print("Lasso Intercept:", lasso_model.intercept_)
print(f"Lasso R²: {r2_lasso:.3f}, MSE: {mse_lasso:.3f}, MAE: {mae_lasso:.3f}")