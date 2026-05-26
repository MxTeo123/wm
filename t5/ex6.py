import os
os.environ.pop("SSLKEYLOGFILE", None)

from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

import matplotlib.pyplot as plt


# 1. Column names for UCI House Votes dataset
columns = [
    "Class Name",
    "handicapped-infants",
    "water-project-cost-sharing",
    "adoption-of-the-budget-resolution",
    "physician-fee-freeze",
    "el-salvador-aid",
    "religious-groups-in-schools",
    "anti-satellite-test-ban",
    "aid-to-nicaraguan-contras",
    "mx-missile",
    "immigration",
    "synfuels-corporation-cutback",
    "education-spending",
    "superfund-right-to-sue",
    "crime",
    "duty-free-exports",
    "export-administration-act-south-africa"
]

# 2. Load local file if available, otherwise fallback to UCI URL
try:
    current_folder = Path(__file__).resolve().parent
except NameError:
    current_folder = Path.cwd()

local_path = current_folder / "house-votes-84.csv"

if local_path.exists() and local_path.stat().st_size > 0:
    try:
        df = pd.read_csv(local_path)

        if "Class Name" not in df.columns:
            df = pd.read_csv(local_path, header=None, names=columns)

    except Exception:
        df = pd.read_csv(local_path, header=None, names=columns)
else:
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/voting-records/house-votes-84.data"
    df = pd.read_csv(url, header=None, names=columns)

print("Dataset head:")
print(df.head())
print()

# 3. Clean class labels
df["Class Name"] = df["Class Name"].map({
    "democrat": 0,
    "republican": 1
})

# 4. Replace votes:
# y -> 1
# n -> 0
# ? -> missing
df = df.replace({
    "y": 1,
    "n": 0,
    "?": pd.NA
})

# 5. Fill missing values with mode of each column
df = df.fillna(df.mode().iloc[0])

# 6. Separate X and y
X = df.drop(columns=["Class Name"]).astype(int).values
y = df["Class Name"].astype(int).values.reshape(-1, 1)

# 7. Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 8. Scaling
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 9. Convert to tensors
X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
X_test_tensor = torch.tensor(X_test, dtype=torch.float32)

y_train_tensor = torch.tensor(y_train, dtype=torch.float32)
y_test_tensor = torch.tensor(y_test, dtype=torch.float32)


# 10. Define model
def build_model():
    return nn.Sequential(
        nn.Linear(16, 8),
        nn.ReLU(),
        nn.Linear(8, 1),
        nn.Sigmoid()
    )


# 11. Train model for a given learning rate
def train_model(learning_rate, epochs=100):
    torch.manual_seed(42)

    model = build_model()

    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    losses = []

    for _ in range(epochs):
        model.train()

        y_pred = model(X_train_tensor)
        loss = criterion(y_pred, y_train_tensor)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        losses.append(loss.item())

    # Evaluate
    model.eval()

    with torch.no_grad():
        probabilities = model(X_test_tensor)
        predictions = (probabilities >= 0.5).float()

    accuracy = accuracy_score(
        y_test_tensor.numpy(),
        predictions.numpy()
    )

    return losses, accuracy


# 12. Try different learning rates
learning_rates = [0.1, 0.01, 0.001]

results = {}

for lr in learning_rates:
    print(f"Training with learning rate: {lr}")

    losses, accuracy = train_model(lr, epochs=100)

    results[f"lr={lr}"] = {
        "losses": losses,
        "accuracy": accuracy
    }

    print(f"Test accuracy for lr={lr}: {accuracy:.4f}")
    print()

# 13. Plot training loss
plt.figure(figsize=(8, 5))

for label, values in results.items():
    plt.plot(values["losses"], label=label)

plt.title("Learning Rate Comparison - House Votes")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("t5_ex6_learning_rate_comparison.png")
plt.show()