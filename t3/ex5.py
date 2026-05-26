import os
os.environ.pop("SSLKEYLOGFILE", None)

import numpy as np
import pandas as pd

from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

# 1. Create a synthetic dataset
np.random.seed(42)

num_samples = 50

X = np.random.rand(num_samples, 2) * 10

# True relationship:
# y = 3 * Feature1 + 2 * Feature2 + noise
y = 3 * X[:, 0] + 2 * X[:, 1] + np.random.normal(0, 5, size=num_samples)

df = pd.DataFrame(X, columns=["Feature1", "Feature2"])
df["Target"] = y

print("Dataset:")
print(df.head())
print()

# 2. Separate features and target
X = df[["Feature1", "Feature2"]]
y = df["Target"]

# 3. Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.3,
    random_state=42
)

# 4. Define the model
tree_reg = DecisionTreeRegressor(random_state=42)

# 5. Define the parameter grid
param_grid = {
    "max_depth": [2, 3, 4, 5, None],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4]
}

# 6. Set up GridSearchCV
grid_search = GridSearchCV(
    estimator=tree_reg,
    param_grid=param_grid,
    cv=5,
    scoring="neg_mean_squared_error",
    n_jobs=-1
)

# 7. Fit grid search on the training set
grid_search.fit(X_train, y_train)

# 8. Find best parameters
print("Best Parameters:", grid_search.best_params_)
print("Best CV score negative MSE:", grid_search.best_score_)
print()

# 9. Evaluate best model on test set
best_model = grid_search.best_estimator_

y_pred_test = best_model.predict(X_test)

r2 = r2_score(y_test, y_pred_test)
mse = mean_squared_error(y_test, y_pred_test)
mae = mean_absolute_error(y_test, y_pred_test)

print(f"Test Set R²: {r2:.3f}")
print(f"Test Set MSE: {mse:.3f}")
print(f"Test Set MAE: {mae:.3f}")