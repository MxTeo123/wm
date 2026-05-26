# Exercițiul 3: Folosiți setul de date despre prețuri imobiliare din California pentru a
# antrena un model de regresie Ridge. Tratați valorile lipsă, folosiți GridSearchCV
# pentru a căuta parametrul optim alpha și afișați eroarea MSE pe setul de test.

import os
os.environ.pop("SSLKEYLOGFILE", None)

import pandas as pd

from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.metrics import mean_squared_error

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder


# 1. Load dataset
url = "https://raw.githubusercontent.com/ageron/handson-ml/master/datasets/housing/housing.csv"
df = pd.read_csv(url)

print("Primele 5 rânduri:")
print(df.head())
print()

print("Valori lipsă:")
print(df.isna().sum())
print()

# 2. Separăm features și target
X = df.drop("median_house_value", axis=1)
y = df["median_house_value"]

# 3. Identificăm coloanele numerice și categorice
numeric_columns = X.select_dtypes(include=["number"]).columns
categorical_columns = X.select_dtypes(include=["object"]).columns

# 4. Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# 5. Pipeline pentru coloane numerice
numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# 6. Pipeline pentru coloane categorice
categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# 7. Aplicăm transformări diferite pe coloane diferite
preprocessor = ColumnTransformer([
    ("num", numeric_transformer, numeric_columns),
    ("cat", categorical_transformer, categorical_columns)
])

# 8. Pipeline complet: preprocessing + model
pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", Ridge())
])

# 9. GridSearch pentru alpha
param_grid = {
    "model__alpha": [0.01, 0.1, 1, 10, 100]
}

grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    cv=5,
    scoring="neg_mean_squared_error"
)

# 10. Antrenare
grid_search.fit(X_train, y_train)

print("Cel mai bun alpha:")
print(grid_search.best_params_)
print()

# 11. Predicție pe test
best_model = grid_search.best_estimator_

y_pred = best_model.predict(X_test)

# 12. Evaluare cu MSE
mse = mean_squared_error(y_test, y_pred)

print("MSE pe test:", mse)