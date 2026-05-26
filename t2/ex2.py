import os
os.environ.pop("SSLKEYLOGFILE", None)

import pandas as pd

from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, classification_report

# 1. Load the Wine dataset
wine = load_wine()

X = wine.data
y = wine.target

# Optional: inspect data
df = pd.DataFrame(X, columns=wine.feature_names)
df["target"] = y

print("Primele 5 rânduri:")
print(df.head())
print()

# 2. Split the data into train/test
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 3. Train Naive Bayes
nb_model = GaussianNB()
nb_model.fit(X_train, y_train)
y_pred_nb = nb_model.predict(X_test)

# 4. Train Logistic Regression
# Logistic Regression beneficiază de scalare, deci folosim pipeline:
# StandardScaler -> LogisticRegression
logreg_model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=1000)
)

logreg_model.fit(X_train, y_train)
y_pred_logreg = logreg_model.predict(X_test)

# 5. Compare metrics
metrics = {
    "Naive Bayes": {
        "Accuracy": accuracy_score(y_test, y_pred_nb),
        "Precision": precision_score(y_test, y_pred_nb, average="macro"),
        "Recall": recall_score(y_test, y_pred_nb, average="macro")
    },
    "Logistic Regression": {
        "Accuracy": accuracy_score(y_test, y_pred_logreg),
        "Precision": precision_score(y_test, y_pred_logreg, average="macro"),
        "Recall": recall_score(y_test, y_pred_logreg, average="macro")
    }
}

for model_name, scores in metrics.items():
    print(f"=== {model_name} ===")
    print(f"Accuracy:  {scores['Accuracy']:.3f}")
    print(f"Precision: {scores['Precision']:.3f}")
    print(f"Recall:    {scores['Recall']:.3f}")
    print()

print("Classification report - Naive Bayes:")
print(classification_report(y_test, y_pred_nb, target_names=wine.target_names))

print("Classification report - Logistic Regression:")
print(classification_report(y_test, y_pred_logreg, target_names=wine.target_names))