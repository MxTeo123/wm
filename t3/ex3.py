import os
os.environ.pop("SSLKEYLOGFILE", None)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.tree import DecisionTreeRegressor, plot_tree
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

# 1. Create a synthetic dataset with multiple features
np.random.seed(42)

num_samples = 30

X = np.random.rand(num_samples, 3) * 10

# True relationship:
# Target = 2 * Feature1 + 0.5 * Feature2^2 - 3 * Feature3 + noise
true_y = 2 * X[:, 0] + 0.5 * (X[:, 1] ** 2) - 3 * X[:, 2]

noise = np.random.normal(0, 5, size=num_samples)

y = true_y + noise

# 2. Convert to DataFrame
df = pd.DataFrame(X, columns=["Feature1", "Feature2", "Feature3"])
df["Target"] = y

print("Dataset:")
print(df.head())
print()

# 3. Separate features and target
X = df[["Feature1", "Feature2", "Feature3"]]
y = df["Target"]

# 4. Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.3,
    random_state=42
)

# 5. Create and train the Decision Tree Regressor
tree_reg = DecisionTreeRegressor(
    max_depth=4,
    random_state=42
)

tree_reg.fit(X_train, y_train)

# 6. Predict
y_pred = tree_reg.predict(X_test)

# 7. Evaluate
r2 = r2_score(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)

print(f"R² on test set: {r2:.3f}")
print(f"MSE on test set: {mse:.3f}")
print(f"MAE on test set: {mae:.3f}")
print()

# 8. Inspect feature importances
feature_importances = pd.DataFrame({
    "feature": X.columns,
    "importance": tree_reg.feature_importances_
}).sort_values("importance", ascending=False)

print("Feature importances:")
print(feature_importances)
print()

# 9. Visualize the tree
plt.figure(figsize=(18, 10))
plot_tree(
    tree_reg,
    feature_names=["Feature1", "Feature2", "Feature3"],
    filled=True,
    rounded=True
)

plt.title("Decision Tree Regressor")
plt.tight_layout()
plt.savefig("decision_tree_regressor.png")
plt.show()