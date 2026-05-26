import os
os.environ.pop("SSLKEYLOGFILE", None)

import pandas as pd
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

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

# 4. Feature engineering
df["family_size"] = df["sibsp"] + df["parch"] + 1
df["is_alone"] = (df["family_size"] == 1).astype(int)

# 5. Encoding categorical variables
df = pd.get_dummies(
    df,
    columns=["sex", "embarked"],
    drop_first=True,
    dtype=int
)

# 6. Separate features and target
X = df.drop("survived", axis=1)
y = df["survived"]

# 7. Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 8. Scaling numerical columns
columns_to_scale = ["age", "fare", "family_size"]

scaler = MinMaxScaler()

X_train = X_train.copy()
X_test = X_test.copy()

X_train[columns_to_scale] = scaler.fit_transform(X_train[columns_to_scale])
X_test[columns_to_scale] = scaler.transform(X_test[columns_to_scale])

# 9. Create and train the model
model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

# 10. Make predictions
y_pred = model.predict(X_test)

# 11. Evaluate the model
accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy)
print()
print("Confusion matrix:")
print(confusion_matrix(y_test, y_pred))
print()
print("Classification report:")
print(classification_report(y_test, y_pred))