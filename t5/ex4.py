import os
os.environ.pop("SSLKEYLOGFILE", None)

import torch
import torch.nn as nn
import torch.optim as optim

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

import matplotlib.pyplot as plt


# 1. Load Iris dataset
iris = load_iris()

X = iris.data

# Binary classification:
# 1 = Setosa
# 0 = non-Setosa
y = (iris.target == 0).astype(float)

# 2. Train/validation split
X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.3,
    random_state=42,
    stratify=y
)

# 3. Scaling
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)

# 4. Convert to tensors
X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
X_val_tensor = torch.tensor(X_val, dtype=torch.float32)

y_train_tensor = torch.tensor(y_train.reshape(-1, 1), dtype=torch.float32)
y_val_tensor = torch.tensor(y_val.reshape(-1, 1), dtype=torch.float32)


# 5. Model builder
def build_model(use_dropout=False, use_batchnorm=False):
    layers = []

    layers.append(nn.Linear(4, 16))

    if use_batchnorm:
        layers.append(nn.BatchNorm1d(16))

    layers.append(nn.ReLU())

    if use_dropout:
        layers.append(nn.Dropout(0.5))

    layers.append(nn.Linear(16, 1))
    layers.append(nn.Sigmoid())

    return nn.Sequential(*layers)


# 6. Training function
def train_model(model, epochs=150):
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.01)

    train_losses = []
    val_losses = []

    for _ in range(epochs):
        # Training mode
        model.train()

        y_pred_train = model(X_train_tensor)
        train_loss = criterion(y_pred_train, y_train_tensor)

        optimizer.zero_grad()
        train_loss.backward()
        optimizer.step()

        train_losses.append(train_loss.item())

        # Evaluation mode
        model.eval()

        with torch.no_grad():
            y_pred_val = model(X_val_tensor)
            val_loss = criterion(y_pred_val, y_val_tensor)

        val_losses.append(val_loss.item())

    return train_losses, val_losses


# 7. Accuracy function
def evaluate_model(model):
    model.eval()

    with torch.no_grad():
        probabilities = model(X_val_tensor)
        predictions = (probabilities >= 0.5).float()

    return accuracy_score(
        y_val_tensor.numpy(),
        predictions.numpy()
    )


# 8. Train different configurations
configs = {
    "Baseline": build_model(),
    "With Dropout": build_model(use_dropout=True),
    "With BatchNorm": build_model(use_batchnorm=True),
    "With Dropout + BatchNorm": build_model(use_dropout=True, use_batchnorm=True)
}

results = {}

for label, model in configs.items():
    torch.manual_seed(42)

    print(f"Training: {label}")
    train_losses, val_losses = train_model(model, epochs=150)
    accuracy = evaluate_model(model)

    results[label] = {
        "train_losses": train_losses,
        "val_losses": val_losses,
        "accuracy": accuracy
    }

    print(f"{label} validation accuracy: {accuracy:.4f}")
    print()

# 9. Plot train vs validation loss
plt.figure(figsize=(10, 6))

for label, values in results.items():
    plt.plot(
        values["train_losses"],
        linestyle="--",
        label=f"{label} - Train"
    )

    plt.plot(
        values["val_losses"],
        label=f"{label} - Val"
    )

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training vs Validation Loss - Dropout and BatchNorm")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("t5_ex4_dropout_batchnorm.png")
plt.show()