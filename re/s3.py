# Exercițiul 3: Folosiți setul de date despre prețuri imobiliare din California pentru a
# antrena un model de regresie Ridge. Tratați valorile lipsă, folosiți GridSearchCV
# pentru a căuta parametrul optim alpha și afișați eroarea MSE pe setul de test.

import os
os.environ.pop("SSLKEYLOGFILE", None)

import pandas as pd

from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

url = "https://raw.githubusercontent.com/murpi/wilddata/master/quests/cars.csv"

df = pd.read_csv(url)

df.columns = df.columns.str.strip()

print("Coloane disponibile:")
print(df.columns)
print()

# În fișierul real coloanele sunt 'hp' și 'mpg'.
# Dacă într-o altă variantă apar 'Horsepower' și 'MPG',
# codul de mai jos le suportă și pe acelea.
hp_col = "Horsepower" if "Horsepower" in df.columns else "hp"
mpg_col = "MPG" if "MPG" in df.columns else "mpg"

df[hp_col] = pd.to_numeric(df[hp_col], errors="coerce")
df[mpg_col] = pd.to_numeric(df[mpg_col], errors="coerce")

df = df.dropna(subset=[hp_col, mpg_col])

X = df[[hp_col]]
y = df[mpg_col]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = make_pipeline(
    PolynomialFeatures(degree=2),
    LinearRegression()
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

r2 = r2_score(y_test, y_pred)

print("R²:", r2)