import os
os.environ.pop("SSLKEYLOGFILE", None)

import numpy as np
import pandas as pd

from sklearn.datasets import load_iris
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

# 1. Load the Iris dataset
iris = load_iris()

df = pd.DataFrame(
    iris.data,
    columns=iris.feature_names
)

print("Original data:")
print(df.head())
print()

# 2. Introduce artificial missing values
df.iloc[5:10, 2] = np.nan

print("Data with missing values:")
print(df.iloc[5:12])
print()

print("Missing values per column:")
print(df.isna().sum())
print()

# 3. Handle missing values using mean imputation
imputer = SimpleImputer(strategy="mean")

df_imputed_array = imputer.fit_transform(df)

df_imputed = pd.DataFrame(
    df_imputed_array,
    columns=df.columns
)

print("After imputation:")
print(df_imputed.iloc[5:12])
print()

print("Missing values after imputation:")
print(df_imputed.isna().sum())
print()

# 4. Scale the data
scaler = StandardScaler()

df_scaled_array = scaler.fit_transform(df_imputed)

df_scaled = pd.DataFrame(
    df_scaled_array,
    columns=df.columns
)

print("Scaled data:")
print(df_scaled.head())
print()

print("Mean after scaling:")
print(df_scaled.mean())
print()

print("Standard deviation after scaling:")
print(df_scaled.std())