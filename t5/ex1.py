import os
os.environ.pop("SSLKEYLOGFILE", None)

import numpy as np
from sklearn.metrics import accuracy_score


class Perceptron:
    def __init__(self, lr=0.1, epochs=50):
        self.lr = lr
        self.epochs = epochs
        self.weights = None

    def fit(self, X, y):
        # Adăugăm bias: o coloană de 1 la finalul lui X
        X_with_bias = np.hstack([X, np.ones((X.shape[0], 1))])

        # Inițializăm greutățile
        np.random.seed(42)
        self.weights = np.random.randn(X_with_bias.shape[1])

        # Antrenare
        for _ in range(self.epochs):
            for xi, yi in zip(X_with_bias, y):
                pred = self.predict_single(xi)
                error = yi - pred

                # Actualizare greutăți
                self.weights += self.lr * error * xi

    def predict_single(self, x):
        # Sumă ponderată
        z = np.dot(x, self.weights)

        # Funcție de activare tip step
        return 1 if z >= 0 else 0

    def predict(self, X):
        X_with_bias = np.hstack([X, np.ones((X.shape[0], 1))])
        return np.array([self.predict_single(xi) for xi in X_with_bias])


# 1. Dataset liniar separabil:
# label = 1 dacă y > x, altfel 0
np.random.seed(42)

X_linear = np.random.rand(100, 2)
y_linear = (X_linear[:, 1] > X_linear[:, 0]).astype(int)

perceptron_linear = Perceptron(lr=0.1, epochs=50)
perceptron_linear.fit(X_linear, y_linear)

pred_linear = perceptron_linear.predict(X_linear)

print("Linearly separable dataset accuracy:")
print(accuracy_score(y_linear, pred_linear))
print()


# 2. XOR dataset: neliniar separabil
X_xor = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
])

y_xor = np.array([0, 1, 1, 0])

perceptron_xor = Perceptron(lr=0.1, epochs=50)
perceptron_xor.fit(X_xor, y_xor)

pred_xor = perceptron_xor.predict(X_xor)

print("XOR dataset predictions:")
print(pred_xor)

print("XOR dataset accuracy:")
print(accuracy_score(y_xor, pred_xor))