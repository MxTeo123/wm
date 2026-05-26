import os
os.environ.pop("SSLKEYLOGFILE", None)

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN

# 1. Load Iris dataset
iris = load_iris()

df = pd.DataFrame(
    iris.data,
    columns=iris.feature_names
)

# 2. Scale data
scaler = StandardScaler()

df_scaled = pd.DataFrame(
    scaler.fit_transform(df),
    columns=df.columns
)

# 3. Apply DBSCAN
dbscan = DBSCAN(
    eps=0.8,
    min_samples=5
)

labels = dbscan.fit_predict(df_scaled)

# 4. Add labels to DataFrame
df_result = df.copy()
df_result["cluster"] = labels

# 5. Count clusters and outliers
print("DBSCAN label counts:")
print(df_result["cluster"].value_counts().sort_index())
print()

num_outliers = (labels == -1).sum()
print("Number of outliers:", num_outliers)
print()

print("First rows with DBSCAN labels:")
print(df_result.head())

# 6. Visualization
plt.figure(figsize=(8, 5))
plt.scatter(
    df_scaled["sepal length (cm)"],
    df_scaled["petal length (cm)"],
    c=labels
)

plt.xlabel("sepal length scaled")
plt.ylabel("petal length scaled")
plt.title("DBSCAN Clustering on Iris")
plt.tight_layout()
plt.savefig("t4_ex3_dbscan.png")
plt.show()