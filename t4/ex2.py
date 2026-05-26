import os
os.environ.pop("SSLKEYLOGFILE", None)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# 1. Load Iris dataset
iris = load_iris()

df = pd.DataFrame(
    iris.data,
    columns=iris.feature_names
)

# 2. Introduce artificial missing values
df.iloc[5:10, 2] = np.nan

# 3. Impute missing values
imputer = SimpleImputer(strategy="mean")
df_imputed = pd.DataFrame(
    imputer.fit_transform(df),
    columns=df.columns
)

# 4. Scale data
scaler = StandardScaler()
df_scaled = pd.DataFrame(
    scaler.fit_transform(df_imputed),
    columns=df.columns
)

# 5. Apply K-Means
kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

kmeans.fit(df_scaled)

# 6. Extract cluster labels
labels = kmeans.labels_

# 7. Add labels to a copy of the original data
df_result = df_imputed.copy()
df_result["cluster"] = labels

print("Cluster counts:")
print(df_result["cluster"].value_counts())
print()

print("First rows with cluster labels:")
print(df_result.head())
print()

print("Cluster centers, scaled space:")
print(pd.DataFrame(kmeans.cluster_centers_, columns=df.columns))
print()

# 8. Simple visualization using two features
plt.figure(figsize=(8, 5))
plt.scatter(
    df_scaled["sepal length (cm)"],
    df_scaled["petal length (cm)"],
    c=labels
)

plt.xlabel("sepal length scaled")
plt.ylabel("petal length scaled")
plt.title("K-Means Clustering on Iris")
plt.tight_layout()
plt.savefig("t4_ex2_kmeans.png")
plt.show()