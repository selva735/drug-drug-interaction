"""Simple logistic regression implemented in pure Python."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, List


@dataclass
class LogisticRegressionModel:
    learning_rate: float = 0.1
    epochs: int = 800
    weights: Dict[str, float] = field(default_factory=dict)
    bias: float = 0.0

    def _logit(self, x: Dict[str, float]) -> float:
        z = self.bias
        for key, value in x.items():
            z += self.weights.get(key, 0.0) * value
        return z

    @staticmethod
    def _sigmoid(z: float) -> float:
        if z >= 0:
            ez = math.exp(-z)
            return 1.0 / (1.0 + ez)
        ez = math.exp(z)
        return ez / (1.0 + ez)

    def predict_proba_one(self, x: Dict[str, float]) -> float:
        return self._sigmoid(self._logit(x))

    def fit(self, X: List[Dict[str, float]], y: List[int]) -> None:
        if not X:
            raise ValueError("Training data is empty")

        for x in X:
            for key in x:
                self.weights.setdefault(key, 0.0)

        n = float(len(X))
        for _ in range(self.epochs):
            grad_w = {k: 0.0 for k in self.weights}
            grad_b = 0.0
            for x_i, y_i in zip(X, y):
                p = self.predict_proba_one(x_i)
                err = p - y_i
                grad_b += err
                for key, value in x_i.items():
                    grad_w[key] += err * value

            for key in self.weights:
                self.weights[key] -= self.learning_rate * grad_w[key] / n
            self.bias -= self.learning_rate * grad_b / n

    def predict_proba(self, X: Iterable[Dict[str, float]]) -> List[float]:
        return [self.predict_proba_one(x) for x in X]

    def predict(self, X: Iterable[Dict[str, float]], threshold: float = 0.5) -> List[int]:
        return [1 if p >= threshold else 0 for p in self.predict_proba(X)]
