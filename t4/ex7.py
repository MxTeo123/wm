import os
os.environ.pop("SSLKEYLOGFILE", None)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler

# 1. Generate synthetic normal data
np.random.seed(42)

normal_data = np.random.normal(
    loc=50,
    scale=10,
    size=(200, 2)
)

# 2. Generate anomalous data
outliers = np.array([
    [100, 100],
    [10, 90],
    [90, 10],
    [120, 40],
    [40, 120]
])

# 3. Combine data
X = np.vstack((normal_data, outliers))

df = pd.DataFrame(X, columns=["feature1", "feature2"])

# 4. Scale data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df)

# 5. Apply DBSCAN
dbscan = DBSCAN(
    eps=0.5,
    min_samples=5
)

labels = dbscan.fit_predict(X_scaled)

df["cluster"] = labels
df["is_outlier"] = df["cluster"] == -1

# 6. Report outliers
print("Cluster counts:")
print(df["cluster"].value_counts().sort_index())
print()

print("Detected outliers:")
print(df[df["is_outlier"]])
print()

print("Number of detected outliers:", df["is_outlier"].sum())

# 7. Visualization
plt.figure(figsize=(8, 5))

plt.scatter(
    df["feature1"],
    df["feature2"],
    c=df["cluster"]
)

plt.xlabel("feature1")
plt.ylabel("feature2")
plt.title("DBSCAN Anomaly Detection")
plt.tight_layout()
plt.savefig("t4_ex7_anomaly_detection.png")
plt.show()