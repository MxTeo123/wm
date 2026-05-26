import os
os.environ.pop("SSLKEYLOGFILE", None)

import pandas as pd
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler

# 1. Load the Titanic dataset
df = sns.load_dataset("titanic")

# 2. Keep only useful columns
df = df[[
    "survived",
    "pclass",
    "sex",
    "age",
    "sibsp",
    "parch",
    "fare",
    "embarked"
]].copy()

# 3. Handle missing values
df["age"] = df["age"].fillna(df["age"].median())
df["embarked"] = df["embarked"].fillna(df["embarked"].mode()[0])

# 4. Feature engineering: create family_size
df["family_size"] = df["sibsp"] + df["parch"] + 1

# 5. Feature engineering: create is_alone
df["is_alone"] = (df["family_size"] == 1).astype(int)

# 6. Encode categorical variables
df = pd.get_dummies(
    df,
    columns=["sex", "embarked"],
    drop_first=True
)

# 7. Scale numerical columns
scaler = MinMaxScaler()

columns_to_scale = ["age", "fare", "family_size"]

df[columns_to_scale] = scaler.fit_transform(df[columns_to_scale])

# 8. Display result
print(df.head())
print(df.info())