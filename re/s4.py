# Exercițiul 4: Antrenați o rețea neuronală simplă (cu un strat ascuns) în PyTorch
# pentru clasificarea cifrelor folosind setul de date load_digits din sklearn.
# Afișați acuratețea pe setul de test după 10 de epoci.

import os
os.environ.pop("SSLKEYLOGFILE", None)

import torch
import torch.nn as nn
import torch.optim as optim

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

# 1. Load dataset
digits = load_digits()

X = digits.data
y = digits.target

# 2. Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 3. Scale data
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 4. Convert to PyTorch tensors
X_train = torch.tensor(X_train, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)

y_train = torch.tensor(y_train, dtype=torch.long)
y_test = torch.tensor(y_test, dtype=torch.long)

# 5. Define simple neural network
model = nn.Sequential(
    nn.Linear(64, 32),
    nn.ReLU(),
    nn.Linear(32, 10)
)

# 6. Loss and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

# 7. Train for 10 epochs
epochs = 10

for epoch in range(epochs):
    outputs = model(X_train)

    loss = criterion(outputs, y_train)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    print(f"Epoch {epoch + 1}, Loss: {loss.item():.4f}")

# 8. Evaluate
with torch.no_grad():
    test_outputs = model(X_test)
    y_pred = torch.argmax(test_outputs, dim=1)

accuracy = accuracy_score(y_test.numpy(), y_pred.numpy())

print("Test accuracy:", accuracy)