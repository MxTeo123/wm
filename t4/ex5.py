import os
os.environ.pop("SSLKEYLOGFILE", None)

import numpy as np
import pandas as pd

from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.metrics import silhouette_score

# 1. Load and scale Iris dataset
iris = load_iris()

X = iris.data

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 2. Fit clustering methods
kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

kmeans_labels = kmeans.fit_predict(X_scaled)

dbscan = DBSCAN(
    eps=0.8,
    min_samples=5
)

dbscan_labels = dbscan.fit_predict(X_scaled)

agg = AgglomerativeClustering(
    n_clusters=3,
    linkage="ward"
)

agg_labels = agg.fit_predict(X_scaled)

# 3. Helper function for safe silhouette score
def safe_silhouette_score(X_data, labels, algorithm_name):
    unique_labels = set(labels)

    # silhouette_score needs at least 2 clusters
    # and fewer clusters than samples.
    if len(unique_labels) < 2:
        print(f"{algorithm_name}: silhouette score cannot be computed; only one cluster.")
        return None

    if len(unique_labels) >= len(labels):
        print(f"{algorithm_name}: silhouette score cannot be computed; too many clusters.")
        return None

    score = silhouette_score(X_data, labels)
    print(f"{algorithm_name} silhouette score: {score:.3f}")
    return score

# 4. Compute scores
scores = {
    "KMeans": safe_silhouette_score(X_scaled, kmeans_labels, "KMeans"),
    "DBSCAN": safe_silhouette_score(X_scaled, dbscan_labels, "DBSCAN"),
    "Agglomerative": safe_silhouette_score(X_scaled, agg_labels, "Agglomerative")
}

print()
print("Cluster distributions:")

for name, labels in [
    ("KMeans", kmeans_labels),
    ("DBSCAN", dbscan_labels),
    ("Agglomerative", agg_labels)
]:
    print(name)
    print(pd.Series(labels).value_counts().sort_index())
    print()