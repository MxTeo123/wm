# Exercițiul 2: Creați un model de clasificare text folosind un subset din 20 Newsgroups,
# cu două clase: 'sci.space' și 'rec.sport.hockey'. Vectorizați textul, antrenați modelul și
# calculați acuratețea pe setul de test.

import os
os.environ.pop("SSLKEYLOGFILE", None)

from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report


# 1. Alegem cele două clase cerute
categories = ["sci.space", "rec.sport.hockey"]

# 2. Încărcăm datasetul
data = fetch_20newsgroups(
    subset="all",
    categories=categories,
    remove=("headers", "footers", "quotes")
)

X = data.data
y = data.target

# 3. Împărțim în train și test
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 4. Vectorizăm textele
vectorizer = CountVectorizer(stop_words="english")

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# 5. Antrenăm modelul
model = MultinomialNB()

model.fit(X_train_vec, y_train)

# 6. Prezicem pe test
y_pred = model.predict(X_test_vec)

# 7. Evaluăm
accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy)
print()
print(classification_report(
    y_test,
    y_pred,
    target_names=data.target_names
))