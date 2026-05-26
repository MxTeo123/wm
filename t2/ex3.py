import os
os.environ.pop("SSLKEYLOGFILE", None)

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# 1. Load the Wine dataset
wine = load_wine()

X = wine.data
y = wine.target

df = pd.DataFrame(X, columns=wine.feature_names)
df["target"] = y

print("Primele 5 rânduri:")
print(df.head())
print()

# 2. Split into train/test
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 3. Train a Decision Tree Classifier
# max_depth=3 limitează adâncimea arborelui, ca să reducem overfitting-ul.
tree_model = DecisionTreeClassifier(
    max_depth=3,
    random_state=42
)

tree_model.fit(X_train, y_train)

# 4. Predict on test set
y_pred = tree_model.predict(X_test)

# 5. Evaluate
accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy)
print()

print("Confusion matrix:")
print(confusion_matrix(y_test, y_pred))
print()

print("Classification report:")
print(classification_report(y_test, y_pred, target_names=wine.target_names))

# 6. Feature importances
feature_importances = pd.DataFrame({
    "feature": wine.feature_names,
    "importance": tree_model.feature_importances_
}).sort_values("importance", ascending=False)

print("Feature importances:")
print(feature_importances)
print()

# 7. Visualize the tree
plt.figure(figsize=(18, 10))
plot_tree(
    tree_model,
    feature_names=wine.feature_names,
    class_names=wine.target_names,
    filled=True,
    rounded=True
)

plt.title("Decision Tree for Wine Classification")
plt.tight_layout()
plt.savefig("wine_decision_tree.png")
plt.show()