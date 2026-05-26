# Exercițiul 4: Implementați o rețea neuronală simplă folosind PyTorch pentru a clasifica
# datele din setul Iris. Antrenați modelul pentru 100 de epoci și afișați acuratețea pe
# setul de test.

import os
os.environ.pop("SSLKEYLOGFILE", None)

import torch
import torch.nn as nn
import torch.optim as optim

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score


# 1. Load Iris dataset
iris = load_iris()

X = iris.data
y = iris.target

# 2. Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 3. Scaling
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 4. Convertim în tensori PyTorch
X_train = torch.tensor(X_train, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)

y_train = torch.tensor(y_train, dtype=torch.long)
y_test = torch.tensor(y_test, dtype=torch.long)

# 5. Definim modelul
model = nn.Sequential(
    nn.Linear(4, 16),
    nn.ReLU(),
    nn.Linear(16, 3)
)

# 6. Loss și optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

# 7. Training loop
epochs = 100

for epoch in range(epochs):
    outputs = model(X_train)

    loss = criterion(outputs, y_train)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 10 == 0:
        print(f"Epoch {epoch + 1}, Loss: {loss.item():.4f}")

# 8. Evaluare pe test
with torch.no_grad():
    test_outputs = model(X_test)
    y_pred = torch.argmax(test_outputs, dim=1)

accuracy = accuracy_score(y_test.numpy(), y_pred.numpy())

print("Test accuracy:", accuracy)