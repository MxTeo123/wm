import os
os.environ.pop("SSLKEYLOGFILE", None)

import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt


# 1. Create dataset
# Avem puncte 2D: [x, y]
# label = 1 dacă y > x, altfel 0
torch.manual_seed(42)

X = torch.rand(200, 2)
y = (X[:, 1] > X[:, 0]).float().unsqueeze(1)

# 2. Define MLP model
model = nn.Sequential(
    nn.Linear(2, 8),
    nn.ReLU(),
    nn.Linear(8, 1),
    nn.Sigmoid()
)

# 3. Loss and optimizer
criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=0.05)

# 4. Training loop
epochs = 100
losses = []

for epoch in range(epochs):
    # Forward pass
    y_pred = model(X)

    # Compute loss
    loss = criterion(y_pred, y)

    # Backpropagation
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    losses.append(loss.item())

    if (epoch + 1) % 10 == 0:
        print(f"Epoch {epoch + 1}, Loss: {loss.item():.4f}")

# 5. Evaluation
with torch.no_grad():
    probabilities = model(X)
    predictions = (probabilities >= 0.5).float()
    accuracy = (predictions == y).float().mean()

print()
print(f"Training accuracy: {accuracy.item():.4f}")

# 6. Plot loss
plt.figure(figsize=(8, 5))
plt.plot(losses)
plt.title("Training Loss - Simple MLP")
plt.xlabel("Epoch")
plt.ylabel("Binary Cross-Entropy Loss")
plt.grid(True)
plt.tight_layout()
plt.savefig("t5_ex2_mlp_loss.png")
plt.show()