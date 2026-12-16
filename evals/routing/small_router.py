"""A small text classifier that picks the specialist for a first message.

Words and word pairs, weighted by how rare they are, into a softmax regression. Trained in seconds
on a laptop CPU, no download, the same result every time. It lives in evals/: the agent doesn't use it
(docs/decisions/009-small-router.md).
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from itertools import pairwise

import numpy as np

STEPS = 400
LEARNING_RATE = 5.0
L2 = 1e-4


def features(text: str) -> list[str]:
    words = re.findall(r"[a-z0']+", re.sub(r"\d+", "0", text.lower()))
    return words + [f"{a} {b}" for a, b in pairwise(words)]


@dataclass
class SmallRouter:
    labels: list[str]
    vocabulary: dict[str, int]
    rarity: np.ndarray
    weights: np.ndarray  # features x labels
    bias: np.ndarray

    @classmethod
    def train(cls, texts: list[str], labels: list[str]) -> SmallRouter:
        names = sorted(set(labels))
        seen = Counter(f for text in texts for f in set(features(text)))
        vocabulary = {f: i for i, f in enumerate(sorted(seen))}
        counts = np.array([seen[f] for f in vocabulary], dtype=float)
        rarity = np.log((1 + len(texts)) / (1 + counts)) + 1
        size = len(vocabulary)
        router = cls(names, vocabulary, rarity, np.zeros((size, len(names))), np.zeros(len(names)))

        x = np.stack([router._vector(text) for text in texts])
        y = np.eye(len(names))[[names.index(label) for label in labels]]
        # Each label counts the same in total, however many examples it has.
        balance = (len(texts) / (len(names) * y.sum(axis=0)))[y.argmax(axis=1)][:, None]
        for _ in range(STEPS):
            error = (_softmax(x @ router.weights + router.bias) - y) * balance / len(texts)
            router.weights -= LEARNING_RATE * (x.T @ error + L2 * router.weights)
            router.bias -= LEARNING_RATE * error.sum(axis=0)
        return router

    def predict(self, text: str) -> tuple[str, float]:
        """The specialist and how sure the model is (0 to 1)."""
        chances = _softmax(self._vector(text) @ self.weights + self.bias)
        best = int(chances.argmax())
        return self.labels[best], float(chances[best])

    def _vector(self, text: str) -> np.ndarray:
        vector = np.zeros(len(self.vocabulary))
        for feature, n in Counter(features(text)).items():
            if feature in self.vocabulary:
                vector[self.vocabulary[feature]] = n
        vector *= self.rarity
        length = np.linalg.norm(vector)
        return vector / length if length else vector


def _softmax(scores: np.ndarray) -> np.ndarray:
    powers = np.exp(scores - scores.max(axis=-1, keepdims=True))
    return powers / powers.sum(axis=-1, keepdims=True)
