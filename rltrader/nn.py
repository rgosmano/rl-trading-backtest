"""A small fully-connected network with hand-written backpropagation and Adam.

No deep-learning library: forward pass, gradients and the optimiser are all
here in ~100 lines of NumPy. tests/test_nn.py checks the gradients against
finite differences.
"""

from __future__ import annotations

import numpy as np


class MLP:
    """Linear -> ReLU -> ... -> Linear. The last layer has no activation."""

    def __init__(self, sizes: list[int], rng: np.random.Generator):
        self.sizes = list(sizes)
        self.W = [
            rng.normal(0.0, np.sqrt(2.0 / n_in), size=(n_in, n_out))  # He initialisation
            for n_in, n_out in zip(sizes[:-1], sizes[1:])
        ]
        self.b = [np.zeros(n_out) for n_out in sizes[1:]]
        self._acts: list[np.ndarray] | None = None

    @property
    def params(self) -> list[np.ndarray]:
        return self.W + self.b

    def forward(self, x: np.ndarray, cache: bool = False) -> np.ndarray:
        acts = [x]
        a = x
        last = len(self.W) - 1
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            a = a @ W + b
            if i < last:
                a = np.maximum(a, 0.0)
            acts.append(a)
        if cache:
            self._acts = acts
        return a

    def backward(self, d_out: np.ndarray) -> list[np.ndarray]:
        """Given dLoss/dOutput for the cached forward pass, return dLoss/dParams."""
        assert self._acts is not None, "call forward(..., cache=True) first"
        acts = self._acts
        gW = [None] * len(self.W)
        gb = [None] * len(self.b)
        delta = d_out
        for i in reversed(range(len(self.W))):
            gW[i] = acts[i].T @ delta
            gb[i] = delta.sum(axis=0)
            if i > 0:
                # Back through the linear layer, then through the ReLU before it.
                delta = (delta @ self.W[i].T) * (acts[i] > 0)
        return gW + gb

    def copy_from(self, other: "MLP") -> None:
        for p, q in zip(self.params, other.params):
            p[...] = q

    def soft_update_from(self, other: "MLP", tau: float) -> None:
        for p, q in zip(self.params, other.params):
            p *= 1.0 - tau
            p += tau * q

    def get_weights(self) -> list[np.ndarray]:
        return [p.copy() for p in self.params]

    def set_weights(self, weights: list[np.ndarray]) -> None:
        for p, w in zip(self.params, weights):
            p[...] = w


class Adam:
    def __init__(self, params: list[np.ndarray], lr: float = 1e-3,
                 beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8):
        self.params = params
        self.lr, self.beta1, self.beta2, self.eps = lr, beta1, beta2, eps
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0

    def step(self, grads: list[np.ndarray], max_grad_norm: float | None = None) -> None:
        if max_grad_norm is not None:
            norm = np.sqrt(sum(float((g * g).sum()) for g in grads))
            if norm > max_grad_norm:
                grads = [g * (max_grad_norm / norm) for g in grads]
        self.t += 1
        correction = np.sqrt(1.0 - self.beta2 ** self.t) / (1.0 - self.beta1 ** self.t)
        for p, g, m, v in zip(self.params, grads, self.m, self.v):
            m *= self.beta1
            m += (1.0 - self.beta1) * g
            v *= self.beta2
            v += (1.0 - self.beta2) * g * g
            p -= self.lr * correction * m / (np.sqrt(v) + self.eps)
