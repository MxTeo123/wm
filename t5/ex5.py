import os
os.environ.pop("SSLKEYLOGFILE", None)

import torch
import torch.nn as nn
import torch.optim as optim

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

import matplotlib.pyplot as plt


# 1. Load dataset
data = load_breast_cancer()

X = data.data
y = data.target.reshape(-1, 1)

# Binary labels:
# 0 = malignant
# 1 = benign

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

# 4. Convert to tensors
X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
X_test_tensor = torch.tensor(X_test, dtype=torch.float32)

y_train_tensor = torch.tensor(y_train, dtype=torch.float32)
y_test_tensor = torch.tensor(y_test, dtype=torch.float32)


# 5. Model definition
def build_model():
    return nn.Sequential(
        nn.Linear(30, 16),
        nn.ReLU(),
        nn.Linear(16, 1),
        nn.Sigmoid()
    )


# 6. Training function
def train_model(optimizer_class, optimizer_name, epochs=100):
    torch.manual_seed(42)

    model = build_model()
    criterion = nn.BCELoss()
    optimizer = optimizer_class(model.parameters(), lr=0.01)

    losses = []

    for _ in range(epochs):
        model.train()

        y_pred = model(X_train_tensor)
        loss = criterion(y_pred, y_train_tensor)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        losses.append(loss.item())

    # Test accuracy
    model.eval()

    with torch.no_grad():
        probabilities = model(X_test_tensor)
        predictions = (probabilities >= 0.5).float()

    accuracy = accuracy_score(
        y_test_tensor.numpy(),
        predictions.numpy()
    )

    print(f"{optimizer_name} test accuracy: {accuracy:.4f}")

    return losses, accuracy


# 7. Compare optimizers
optimizers = {
    "SGD": optim.SGD,
    "Adam": optim.Adam,
    "RMSprop": optim.RMSprop
}

results = {}

for name, optimizer_class in optimizers.items():
    print(f"Training with {name}")
    losses, accuracy = train_model(optimizer_class, name, epochs=100)

    results[name] = {
        "losses": losses,
        "accuracy": accuracy
    }

    print()

# 8. Plot training loss
plt.figure(figsize=(8, 5))

for name, values in results.items():
    plt.plot(values["losses"], label=name)

plt.title("Optimizer Comparison - Breast Cancer Dataset")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("t5_ex5_optimizer_comparison.png")
plt.show()