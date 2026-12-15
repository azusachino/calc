# deep-learning-3b1b

From-scratch NumPy implementations following 3Blue1Brown's *Deep Learning* series, cross-checked against PyTorch autograd.

## Chapters 1–4: The 784-Neuron Digit Classifier

The classic network from Chapters 1–4 takes a flattened 28×28 grayscale digit (`784` pixel activations in `[0, 1]`), passes it through two 16-neuron ReLU hidden layers (or classic sigmoid with `--activation sigmoid`), and outputs 10 digit activations in `(0, 1)`:

```text
784 -> 16 -> 16 -> 10   (13,002 trainable parameters)
  Layer 1: 784 * 16 + 16 = 12,560
  Layer 2:  16 * 16 + 16 =    272
  Layer 3:  16 * 10 + 10 =    170
```

| 3b1b Chapter | Concept | Where in code |
| --- | --- | --- |
| Ch. 1 — What is a neural network? | `784 -> 16 -> 16 -> 10`, ReLU hidden / sigmoid output, `z = W a + b` | `MLP.forward` in `src/deep_learning_3b1b/mlp.py` |
| Ch. 2 — Gradient descent | Sum-of-squares cost `sum((a^(L) - y)^2)`, mini-batch SGD | `mse_cost`, `MLP.sgd_step`, `train_mlp` |
| Ch. 3–4 — Backpropagation & calculus | Chain rule through `delta^(L)` and `delta^(l)` | `MLP.backward` |
| Verification | Exact gradient match against PyTorch autograd (`float64`) | `verify_gradients_with_torch` |

Still working through Chapters 1–2? Read [`docs/ch01-02-study-notes.md`](docs/ch01-02-study-notes.md) — a slow, code-tied walkthrough of the network and gradient descent with hands-on experiments.

## Quick start

Sync the workspace from `vendor/calc/`:

```sh
uv sync --all-packages
```

Inspect the 13,002-parameter layout and verify hand-written NumPy backprop against PyTorch autograd (offline):

```sh
uv run --package deep-learning-3b1b python -m deep_learning_3b1b.train --inspect --synthetic
```

Train offline on synthetic 28×28 digits:

```sh
uv run --package deep-learning-3b1b python -m deep_learning_3b1b.train --synthetic --epochs 20
```

Train on real MNIST (downloads once into gitignored `vendor/calc/artifacts/mnist/`):

```sh
uv run --package deep-learning-3b1b python -m deep_learning_3b1b.train --epochs 15
uv run --package deep-learning-3b1b python -m deep_learning_3b1b.train --activation sigmoid --epochs 15
uv run --package deep-learning-3b1b python -m deep_learning_3b1b.train --compare --epochs 10
```

Run the unit tests:

```sh
uv run --package deep-learning-3b1b python -m unittest discover -s packages/deep-learning-3b1b/tests
```
