import os
os.environ.pop("SSLKEYLOGFILE", None)

import pandas as pd

from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# 1. Load the Wine dataset
wine = load_wine()

X = wine.data
y = wine.target

# Optional: convert to DataFrame for easier viewing
df = pd.DataFrame(X, columns=wine.feature_names)
df["target"] = y

print("Primele 5 rânduri din dataset:")
print(df.head())
print()

# 2. Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 3. Train a Naive Bayes classifier
model = GaussianNB()

model.fit(X_train, y_train)

# 4. Predict on the test set
y_pred = model.predict(X_test)

# 5. Evaluate
accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy)
print()

print("Confusion matrix:")
print(confusion_matrix(y_test, y_pred))
print()

print("Classification report:")
print(classification_report(y_test, y_pred, target_names=wine.target_names))