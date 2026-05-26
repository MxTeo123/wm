import os
os.environ.pop("SSLKEYLOGFILE", None)

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering
from scipy.cluster.hierarchy import dendrogram, linkage

# 1. Load Iris dataset
iris = load_iris()

df = pd.DataFrame(
    iris.data,
    columns=iris.feature_names
)

# 2. Scale the data
scaler = StandardScaler()

df_scaled = pd.DataFrame(
    scaler.fit_transform(df),
    columns=df.columns
)

# 3. Apply Agglomerative Clustering
agg = AgglomerativeClustering(
    n_clusters=3,
    linkage="ward"
)

labels = agg.fit_predict(df_scaled)

# 4. Add cluster labels
df_result = df.copy()
df_result["cluster"] = labels

print("Agglomerative clustering label counts:")
print(df_result["cluster"].value_counts().sort_index())
print()

print("First rows with cluster labels:")
print(df_result.head())
print()

# 5. Create linkage matrix
linked = linkage(df_scaled, method="ward")

# 6. Plot dendrogram
plt.figure(figsize=(14, 7))

dendrogram(
    linked,
    truncate_mode="level",
    p=5
)

plt.title("Agglomerative Clustering Dendrogram")
plt.xlabel("Sample index or cluster size")
plt.ylabel("Distance")
plt.tight_layout()
plt.savefig("t4_ex4_dendrogram.png")
plt.show()