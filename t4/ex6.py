import os
os.environ.pop("SSLKEYLOGFILE", None)

import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# 1. Generate synthetic customer data
np.random.seed(42)

num_customers = 50

df_customers = pd.DataFrame({
    "purchase_frequency": np.random.randint(1, 15, num_customers),
    "average_spent": np.random.randint(10, 500, num_customers),
    "loyalty_score": np.random.randint(1, 6, num_customers)
})

print("Raw customer data:")
print(df_customers.head())
print()

# 2. Scale the data
scaler = StandardScaler()

X_scaled = scaler.fit_transform(df_customers)

# 3. K-Means clustering
kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

clusters = kmeans.fit_predict(X_scaled)

# 4. Add cluster labels
df_customers["cluster"] = clusters

print("Customer data with clusters:")
print(df_customers.head())
print()

print("Cluster counts:")
print(df_customers["cluster"].value_counts().sort_index())
print()

# 5. Inspect segments
segment_summary = df_customers.groupby("cluster").agg({
    "purchase_frequency": "mean",
    "average_spent": "mean",
    "loyalty_score": "mean"
})

print("Segment summary:")
print(segment_summary)
print()

# 6. Simple interpretation
for cluster_id, row in segment_summary.iterrows():
    print(f"Cluster {cluster_id}:")

    if row["purchase_frequency"] >= segment_summary["purchase_frequency"].mean():
        frequency_desc = "cumpără des"
    else:
        frequency_desc = "cumpără rar"

    if row["average_spent"] >= segment_summary["average_spent"].mean():
        spending_desc = "cheltuie mult"
    else:
        spending_desc = "cheltuie puțin"

    if row["loyalty_score"] >= segment_summary["loyalty_score"].mean():
        loyalty_desc = "are loialitate mare"
    else:
        loyalty_desc = "are loialitate mică"

    print(f"  - {frequency_desc}")
    print(f"  - {spending_desc}")
    print(f"  - {loyalty_desc}")
    print()