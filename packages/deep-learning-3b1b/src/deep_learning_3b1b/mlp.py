"""3Blue1Brown Chapters 1-4: 784 -> 16 -> 16 -> 10 MLP from scratch in NumPy.

Notation follows Grant Sanderson's Deep Learning series:
- Input layer:  a^(0) in R^784 (flattened 28x28 grayscale pixel intensities in [0, 1])
- Hidden layers: a^(1) in R^16, a^(2) in R^16 (ReLU by default, or classic Sigmoid)
- Output layer: a^(3) in R^10 (sigmoid activations in (0, 1), one neuron per digit 0..9)
- Each layer computes: z^(l) = W^(l) a^(l-1) + b^(l),  a^(l) = f(z^(l))
- Cost on one example: C = sum_j (a^(L)_j - y_j)^2
- Total parameters for (784, 16, 16, 10):
    (784 * 16 + 16) + (16 * 16 + 16) + (16 * 10 + 10) = 12,560 + 272 + 170 = 13,002
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

DEFAULT_LAYERS: tuple[int, ...] = (784, 16, 16, 10)
ActivationName = Literal["relu", "sigmoid"]

FloatArray = NDArray[np.float64]


def relu(z: FloatArray) -> FloatArray:
    """Rectified Linear Unit: max(0, z)."""
    return np.maximum(0.0, np.asarray(z, dtype=np.float64))


def relu_prime(z: FloatArray) -> FloatArray:
    """Derivative of ReLU: 1 for z > 0, 0 otherwise."""
    return (np.asarray(z, dtype=np.float64) > 0.0).astype(np.float64)


def sigmoid(z: FloatArray) -> FloatArray:
    """Numerically stable logistic sigmoid: 1 / (1 + exp(-z))."""
    z = np.asarray(z, dtype=np.float64)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    exp_z = np.exp(z[~pos])
    out[~pos] = exp_z / (1.0 + exp_z)
    return out


def sigmoid_prime(z: FloatArray) -> FloatArray:
    """Derivative of sigmoid: sigma(z) * (1 - sigma(z))."""
    s = sigmoid(z)
    return s * (1.0 - s)


def one_hot(labels: NDArray[np.integer], num_classes: int = 10) -> FloatArray:
    """Encode integer class labels of shape (batch,) as (batch, num_classes)."""
    labels = np.asarray(labels, dtype=np.int64)
    targets = np.zeros((labels.shape[0], num_classes), dtype=np.float64)
    targets[np.arange(labels.shape[0]), labels] = 1.0
    return targets


def mse_cost(predictions: FloatArray, targets: FloatArray) -> float:
    """3b1b sum-of-squares cost averaged over a batch: mean_n sum_j (a_nj - y_nj)^2."""
    diff = predictions - targets
    return float(np.mean(np.sum(diff * diff, axis=1)))


@dataclass(frozen=True)
class ForwardCache:
    """Intermediate values saved during forward propagation for backprop & inspection."""

    activations: list[FloatArray]  # a^(0), a^(1), ..., a^(L), each shape (batch, size_l)
    zs: list[FloatArray]  # z^(1), ..., z^(L), each shape (batch, size_l)


@dataclass(frozen=True)
class Gradients:
    """Gradients of the batch cost with respect to every weight matrix and bias vector."""

    dW: list[FloatArray]
    db: list[FloatArray]


class MLP:
    """Feedforward neural network matching 3b1b Chapters 1-4."""

    def __init__(
        self,
        layers: tuple[int, ...] = DEFAULT_LAYERS,
        activation: ActivationName = "relu",
        seed: int = 1337,
    ) -> None:
        if len(layers) < 2:
            raise ValueError("Network must have at least an input and output layer.")
        if any(size <= 0 for size in layers):
            raise ValueError("Every layer size must be positive.")
        if activation not in ("relu", "sigmoid"):
            raise ValueError(f"Unsupported activation {activation!r}; expected 'relu' or 'sigmoid'.")

        self.layers = tuple(layers)
        self.activation: ActivationName = activation
        rng = np.random.default_rng(seed)

        # W[l] has shape (size_{l+1}, size_l), matching column-vector notation W^(l) a^(l-1) + b^(l).
        # Hidden layers use He init (sqrt(2/fan_in)) for ReLU and 1/sqrt(fan_in) for sigmoid.
        num_layers = len(self.layers) - 1
        self.weights: list[FloatArray] = []
        for idx, (fan_in, fan_out) in enumerate(zip(self.layers[:-1], self.layers[1:], strict=True)):
            is_hidden = idx < num_layers - 1
            gain = 2.0 if (is_hidden and self.activation == "relu") else 1.0
            self.weights.append(rng.normal(0.0, np.sqrt(gain / fan_in), size=(fan_out, fan_in)))
        self.biases: list[FloatArray] = [
            np.zeros(fan_out, dtype=np.float64) for fan_out in self.layers[1:]
        ]

    @property
    def num_parameters(self) -> int:
        """Total trainable scalars (weights + biases)."""
        return sum(w.size + b.size for w, b in zip(self.weights, self.biases, strict=True))

    def layer_param_counts(self) -> list[tuple[int, int, int, int]]:
        """Return (fan_in, fan_out, weight_count, bias_count) for each layer."""
        return [
            (w.shape[1], w.shape[0], w.size, b.size)
            for w, b in zip(self.weights, self.biases, strict=True)
        ]

    def forward(self, x: FloatArray) -> tuple[FloatArray, ForwardCache]:
        """Run a batch of inputs of shape (batch, input_dim) through all layers."""
        a = np.asarray(x, dtype=np.float64)
        if a.ndim == 1:
            a = a[np.newaxis, :]
        if a.shape[1] != self.layers[0]:
            raise ValueError(f"Expected input width {self.layers[0]}, got {a.shape[1]}.")

        activations: list[FloatArray] = [a]
        zs: list[FloatArray] = []
        num_layers = len(self.weights)

        for idx, (w, b) in enumerate(zip(self.weights, self.biases, strict=True)):
            # Row-batch equivalent of W @ a + b: (batch, fan_in) @ (fan_in, fan_out) + (fan_out,)
            z = a @ w.T + b
            is_output = idx == num_layers - 1
            if is_output or self.activation == "sigmoid":
                a = sigmoid(z)
            else:
                a = relu(z)
            zs.append(z)
            activations.append(a)

        return a, ForwardCache(activations=activations, zs=zs)

    def backward(self, cache: ForwardCache, targets: FloatArray) -> Gradients:
        """Compute exact gradients via the 3b1b Chapter 4 backpropagation chain rule."""
        targets = np.asarray(targets, dtype=np.float64)
        batch_size = targets.shape[0]
        num_layers = len(self.weights)

        dW: list[FloatArray | None] = [None] * num_layers
        db: list[FloatArray | None] = [None] * num_layers

        # Output layer error: delta^(L) = dC/da^(L) * sigma'(z^(L))
        # Since C = (1/N) * sum_n sum_j (a_nj - y_nj)^2, dC/da_nj = (2/N) * (a_nj - y_nj).
        # We divide by batch_size when reducing across the batch below.
        a_last = cache.activations[-1]
        z_last = cache.zs[-1]
        delta = 2.0 * (a_last - targets) * sigmoid_prime(z_last)  # (batch, size_L)

        # Walk backward from layer L down to layer 1.
        for layer_idx in range(num_layers - 1, -1, -1):
            a_prev = cache.activations[layer_idx]  # (batch, fan_in)
            dW[layer_idx] = (delta.T @ a_prev) / batch_size
            db[layer_idx] = np.mean(delta, axis=0)

            if layer_idx > 0:
                # Propagate error to previous hidden layer: (W^(l)^T delta^(l)) * f'(z^(l-1))
                z_prev = cache.zs[layer_idx - 1]
                act_prime = relu_prime(z_prev) if self.activation == "relu" else sigmoid_prime(z_prev)
                delta = (delta @ self.weights[layer_idx]) * act_prime

        return Gradients(
            dW=[g for g in dW if g is not None],
            db=[g for g in db if g is not None],
        )

    def sgd_step(self, grads: Gradients, lr: float) -> None:
        """Update weights and biases in-place along the negative gradient."""
        for idx in range(len(self.weights)):
            self.weights[idx] -= lr * grads.dW[idx]
            self.biases[idx] -= lr * grads.db[idx]

    def predict(self, x: FloatArray) -> NDArray[np.int64]:
        """Return the argmax digit class for each row in x."""
        probs, _ = self.forward(x)
        return np.argmax(probs, axis=1)

    def evaluate(self, x: FloatArray, labels: NDArray[np.integer]) -> tuple[float, float]:
        """Return (mse_cost, accuracy) on a dataset."""
        preds, _ = self.forward(x)
        targets = one_hot(labels, num_classes=self.layers[-1])
        loss = mse_cost(preds, targets)
        accuracy = float(np.mean(np.argmax(preds, axis=1) == labels))
        return loss, accuracy


def verify_gradients_with_torch(
    model: MLP,
    x: FloatArray,
    targets: FloatArray,
) -> dict[str, float]:
    """Cross-check hand-derived NumPy backprop against PyTorch reverse-mode autograd.

    Returns a dict of max absolute differences for loss, weights, and biases.
    """
    import torch

    preds_np, cache = model.forward(x)
    loss_np = mse_cost(preds_np, targets)
    grads_np = model.backward(cache, targets)

    x_t = torch.tensor(x, dtype=torch.float64)
    y_t = torch.tensor(targets, dtype=torch.float64)
    weights_t = [torch.tensor(w, dtype=torch.float64, requires_grad=True) for w in model.weights]
    biases_t = [torch.tensor(b, dtype=torch.float64, requires_grad=True) for b in model.biases]

    a_t = x_t
    num_layers = len(weights_t)
    for idx, (w_t, b_t) in enumerate(zip(weights_t, biases_t, strict=True)):
        z_t = a_t @ w_t.T + b_t
        is_output = idx == num_layers - 1
        if is_output or model.activation == "sigmoid":
            a_t = torch.sigmoid(z_t)
        else:
            a_t = torch.relu(z_t)

    loss_t = torch.mean(torch.sum((a_t - y_t) ** 2, dim=1))
    loss_t.backward()

    max_w_diff = 0.0
    max_b_diff = 0.0
    for idx, (w_t, b_t) in enumerate(zip(weights_t, biases_t, strict=True)):
        assert w_t.grad is not None and b_t.grad is not None
        max_w_diff = max(max_w_diff, float(np.max(np.abs(grads_np.dW[idx] - w_t.grad.numpy()))))
        max_b_diff = max(max_b_diff, float(np.max(np.abs(grads_np.db[idx] - b_t.grad.numpy()))))

    return {
        "loss_diff": abs(loss_np - float(loss_t.item())),
        "max_weight_grad_diff": max_w_diff,
        "max_bias_grad_diff": max_b_diff,
    }
