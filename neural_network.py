import math
import random

import pandas as pd


class NeuralNetwork:
    def __init__(
        self,
        input_size=3,
        hidden_size=4,
        output_size=1,
        learning_rate=0.1
    ):
        random.seed(42)
        self.learning_rate = learning_rate

        self.W1 = pd.DataFrame(
            [
                [random.gauss(0, 0.1) for _ in range(hidden_size)]
                for _ in range(input_size)
            ],
            index=["Download", "Upload", "PacketLoss"],
            columns=[f"H{i + 1}" for i in range(hidden_size)]
        )

        self.b1 = pd.Series(
            [0.0] * hidden_size,
            index=self.W1.columns
        )

        self.W2 = pd.DataFrame(
            [
                [random.gauss(0, 0.1) for _ in range(output_size)]
                for _ in range(hidden_size)
            ],
            index=[f"H{i + 1}" for i in range(hidden_size)],
            columns=[f"O{i + 1}" for i in range(output_size)]
        )

        self.b2 = pd.Series(
            [0.0] * output_size,
            index=self.W2.columns
        )

    def sigmoid(self, z):
        return z.map(
            lambda value: 1 / (1 + math.exp(-max(min(value, 500), -500)))
        )

    def sigmoid_derivative(self, value):
        return value * (1 - value)

    def forward(self, X):
        self.z1 = X.dot(self.W1) + self.b1
        self.a1 = self.sigmoid(self.z1)
        self.z2 = self.a1.dot(self.W2) + self.b2
        self.a2 = self.sigmoid(self.z2)
        return self.a2

    def train(self, X, y, epochs=10000):
        for epoch in range(epochs):
            output = self.forward(X)
            error = y - output

            dz2 = error * self.sigmoid_derivative(output)
            dW2 = self.a1.T.dot(dz2) / len(X)
            db2 = dz2.sum(axis=0) / len(X)

            dz1 = pd.DataFrame(
                dz2.to_numpy() @ self.W2.to_numpy().T,
                index=dz2.index,
                columns=self.W2.index
            ) * self.sigmoid_derivative(self.a1)

            dW1 = X.T.dot(dz1) / len(X)
            db1 = dz1.sum(axis=0) / len(X)

            self.W2 += self.learning_rate * dW2
            self.b2 += self.learning_rate * db2
            self.W1 += self.learning_rate * dW1
            self.b1 += self.learning_rate * db1

            if (epoch + 1) % 500 == 0:
                loss = (error ** 2).mean().mean()
                print(f"Эпоха {epoch + 1:5}: ошибка = {loss:.6f}")

    def predict_proba(self, X):
        return self.forward(X)

    def predict(self, X):
        probability = self.predict_proba(X)
        return probability.map(
            lambda value: 1 if value >= 0.5 else 0
        )
