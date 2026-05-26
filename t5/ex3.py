import os
os.environ.pop("SSLKEYLOGFILE", None)

import torch
import torch.nn as nn
import torch.optim as optim

from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

import matplotlib.pyplot as plt


# 1. Load Iris dataset
iris = load_iris()

X = iris.data

# Facem clasificare binară:
# 1 = Setosa
# 0 = non-Setosa
y = (iris.target == 0).astype(float)

# 2. Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.3,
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

y_train_tensor = torch.tensor(y_train.reshape(-1, 1), dtype=torch.float32)
y_test_tensor = torch.tensor(y_test.reshape(-1, 1), dtype=torch.float32)


# 5. Model factory
def build_model(activation_layer):
    return nn.Sequential(
        nn.Linear(4, 8),
        activation_layer,
        nn.Linear(8, 1),
        nn.Sigmoid()
    )


# 6. Training function
def train_model(model, epochs=100):
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.01)

    losses = []

    for _ in range(epochs):
        model.train()

        y_pred = model(X_train_tensor)
        loss = criterion(y_pred, y_train_tensor)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        losses.append(loss.item())

    return losses


# 7. Evaluation function
def evaluate_model(model):
    model.eval()

    with torch.no_grad():
        probabilities = model(X_test_tensor)
        predictions = (probabilities >= 0.5).float()

    return accuracy_score(
        y_test_tensor.numpy(),
        predictions.numpy()
    )


# 8. Try different activation functions
activations = {
    "ReLU": nn.ReLU(),
    "Sigmoid": nn.Sigmoid(),
    "Tanh": nn.Tanh()
}

results = {}
accuracies = {}

for name, activation in activations.items():
    torch.manual_seed(42)

    model = build_model(activation)
    losses = train_model(model, epochs=100)
    accuracy = evaluate_model(model)

    results[name] = losses
    accuracies[name] = accuracy

    print(f"{name} accuracy: {accuracy:.4f}")

# 9. Plot loss curves
plt.figure(figsize=(8, 5))

for name, loss_curve in results.items():
    plt.plot(loss_curve, label=name)

plt.title("Activation Function Comparison - Iris Binary Classification")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("t5_ex3_activation_comparison.png")
plt.show()