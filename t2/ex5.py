import os
os.environ.pop("SSLKEYLOGFILE", None)

import nltk
import numpy as np

from nltk.corpus import movie_reviews

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 1. Download movie_reviews if needed
nltk.download("movie_reviews", quiet=True)

# 2. Load documents and labels
documents = []
labels = []

for category in movie_reviews.categories():
    for fileid in movie_reviews.fileids(category):
        review_text = " ".join(movie_reviews.words(fileid))
        documents.append(review_text)
        labels.append(category)

# Convert labels:
# pos -> 1
# neg -> 0
y = np.array([1 if label == "pos" else 0 for label in labels])

print("Număr review-uri:", len(documents))
print("Primele categorii:", movie_reviews.categories())
print()

# 3. Split dataset
X_train_texts, X_test_texts, y_train, y_test = train_test_split(
    documents,
    y,
    test_size=0.3,
    random_state=42,
    stratify=y
)

# 4. Convert text to numerical features with TF-IDF
vectorizer = TfidfVectorizer(
    stop_words="english",
    max_features=5000
)

X_train = vectorizer.fit_transform(X_train_texts)
X_test = vectorizer.transform(X_test_texts)

# 5. Train Logistic Regression
model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

# 6. Predict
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
    target_names=["negative", "positive"]
))

# 8. Show a few random predictions
rng = np.random.default_rng(42)
random_indices = rng.choice(len(y_test), size=5, replace=False)

for idx in random_indices:
    print("\nReview sample:")
    print(X_test_texts[idx][:300] + "...")
    print(
        "Predicted:",
        "pos" if y_pred[idx] == 1 else "neg",
        "| Actual:",
        "pos" if y_test[idx] == 1 else "neg"
    )