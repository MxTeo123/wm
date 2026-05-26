import os
os.environ.pop("SSLKEYLOGFILE", None)

from pathlib import Path

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# 1. Find spambase.csv relative to this script
try:
    current_folder = Path(__file__).resolve().parent
except NameError:
    current_folder = Path.cwd()

csv_path = current_folder / "spambase.csv"

# 2. Load the Spambase dataset
df = pd.read_csv(csv_path, header=None)

print("Dimensiune dataset:", df.shape)
print("Primele 5 rânduri:")
print(df.head())
print()

# Spambase:
# - primele 57 coloane = features
# - ultima coloană = label
# label: 1 = spam, 0 = not spam

# 3. Separate features and target
X = df.iloc[:, :-1]
y = df.iloc[:, -1]

# 4. Split into training and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.3,
    random_state=42,
    stratify=y
)

# 5. Train Multinomial Naive Bayes
model = MultinomialNB()

model.fit(X_train, y_train)

# 6. Predict on test set
y_pred = model.predict(X_test)

# 7. Evaluate
accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy)
print()

print("Confusion matrix:")
print(confusion_matrix(y_test, y_pred))
print()

print("Classification report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["not spam", "spam"]
))