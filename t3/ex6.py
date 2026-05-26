import os
os.environ.pop("SSLKEYLOGFILE", None)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

# 1. Create a synthetic dataset
np.random.seed(42)

num_samples = 30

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

# 3. Split into training and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.3,
    random_state=42
)

# 4. Feature scaling
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 5. Create and train kNN Regressor
knn = KNeighborsRegressor(n_neighbors=3)

knn.fit(X_train_scaled, y_train)

# 6. Predict
y_pred = knn.predict(X_test_scaled)

# 7. Evaluate
r2 = r2_score(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)

print("kNN Regressor with k=3")
print(f"R² on test set: {r2:.3f}")
print(f"MSE on test set: {mse:.3f}")
print(f"MAE on test set: {mae:.3f}")
print()

# 8. Optional: Explore different k values
results = []

for k in range(1, 11):
    knn_k = KNeighborsRegressor(n_neighbors=k)
    knn_k.fit(X_train_scaled, y_train)

    y_pred_k = knn_k.predict(X_test_scaled)

    results.append({
        "k": k,
        "R2": r2_score(y_test, y_pred_k),
        "MSE": mean_squared_error(y_test, y_pred_k),
        "MAE": mean_absolute_error(y_test, y_pred_k)
    })

results_df = pd.DataFrame(results)

print("Comparison for different k values:")
print(results_df)
print()

# 9. Plot MSE by k
plt.figure(figsize=(8, 5))
plt.plot(results_df["k"], results_df["MSE"], marker="o")
plt.xlabel("k")
plt.ylabel("MSE")
plt.title("Effect of k on kNN Regression")
plt.tight_layout()
plt.savefig("knn_regression_k_comparison.png")
plt.show()