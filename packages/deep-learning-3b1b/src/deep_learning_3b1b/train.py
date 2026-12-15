"""Train and inspect the 3Blue1Brown 784 -> 16 -> 16 -> 10 digit classifier."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from deep_learning_3b1b.data import (
    DigitDataset,
    load_mnist,
    make_synthetic_digits,
    render_ascii,
)
from deep_learning_3b1b.mlp import (
    DEFAULT_LAYERS,
    MLP,
    one_hot,
    verify_gradients_with_torch,
)


def parse_layers(hidden_spec: str) -> tuple[int, ...]:
    """Parse a comma-separated hidden-layer spec like '16,16' into (784, ..., 10)."""
    if not hidden_spec.strip():
        return (784, 10)
    hidden = tuple(int(part.strip()) for part in hidden_spec.split(","))
    return (784, *hidden, 10)


def inspect_network(model: MLP, dataset: DigitDataset) -> None:
    """Print parameter counts, verify backprop against PyTorch, and preview one digit."""
    print(
        f"Architecture: {' -> '.join(str(n) for n in model.layers)} "
        f"(hidden={model.activation}, output=sigmoid)"
    )
    for idx, (fan_in, fan_out, w_count, b_count) in enumerate(model.layer_param_counts(), start=1):
        print(
            f"  Layer {idx}: {fan_in:>3} -> {fan_out:<2} | "
            f"W{idx} ({fan_out}x{fan_in}) = {w_count:>6,} + b{idx} ({fan_out}) = {b_count:>2} "
            f"=> {w_count + b_count:>6,}"
        )
    print(f"Total trainable parameters: {model.num_parameters:,}")

    batch_x = dataset.train_images[:8]
    batch_y = one_hot(dataset.train_labels[:8])
    diffs = verify_gradients_with_torch(model, batch_x, batch_y)
    print("\nNumPy backprop vs PyTorch autograd (float64, batch=8):")
    print(f"  loss diff:            {diffs['loss_diff']:.3e}")
    print(f"  max weight grad diff: {diffs['max_weight_grad_diff']:.3e}")
    print(f"  max bias grad diff:   {diffs['max_bias_grad_diff']:.3e}")

    sample_x = dataset.test_images[0]
    sample_label = int(dataset.test_labels[0])
    probs, _ = model.forward(sample_x)
    print(f"\nSample test digit (true label = {sample_label}, before training):")
    print(render_ascii(sample_x))
    print("Output activations:", " ".join(f"{d}:{probs[0, d]:.2f}" for d in range(10)))


def train_mlp(
    model: MLP,
    dataset: DigitDataset,
    *,
    epochs: int = 15,
    batch_size: int = 32,
    lr: float = 1.5,
    seed: int = 1337,
    verbose: bool = True,
) -> list[tuple[int, float, float, float]]:
    """Run mini-batch SGD and return (epoch, train_loss, test_loss, test_acc) history."""
    rng = np.random.default_rng(seed)
    n_train = dataset.train_images.shape[0]
    history: list[tuple[int, float, float, float]] = []

    train_loss, train_acc = model.evaluate(dataset.train_images, dataset.train_labels)
    test_loss, test_acc = model.evaluate(dataset.test_images, dataset.test_labels)
    if verbose:
        print(
            f"epoch  0/{epochs:<2} | "
            f"train loss {train_loss:.4f} acc {train_acc * 100:5.2f}% | "
            f"test loss {test_loss:.4f} acc {test_acc * 100:5.2f}%"
        )
    history.append((0, train_loss, test_loss, test_acc))

    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        perm = rng.permutation(n_train)
        for start in range(0, n_train, batch_size):
            batch_idx = perm[start : start + batch_size]
            x_batch = dataset.train_images[batch_idx]
            y_batch = one_hot(dataset.train_labels[batch_idx])
            _, cache = model.forward(x_batch)
            grads = model.backward(cache, y_batch)
            model.sgd_step(grads, lr=lr)

        train_loss, train_acc = model.evaluate(dataset.train_images, dataset.train_labels)
        test_loss, test_acc = model.evaluate(dataset.test_images, dataset.test_labels)
        elapsed = time.perf_counter() - t0
        if verbose:
            print(
                f"epoch {epoch:>2}/{epochs:<2} | "
                f"train loss {train_loss:.4f} acc {train_acc * 100:5.2f}% | "
                f"test loss {test_loss:.4f} acc {test_acc * 100:5.2f}% | "
                f"{elapsed:5.1f}s"
            )
        history.append((epoch, train_loss, test_loss, test_acc))

    return history


def compare_activations(
    layers: tuple[int, ...],
    dataset: DigitDataset,
    *,
    epochs: int = 10,
    batch_size: int = 32,
    lr_relu: float = 0.5,
    lr_sigmoid: float = 1.5,
    seed: int = 1337,
) -> dict[str, list[tuple[int, float, float, float]]]:
    """Train both ReLU and Sigmoid hidden-layer variants side by side on the same data."""
    models = {
        "relu": (MLP(layers=layers, activation="relu", seed=seed), lr_relu),
        "sigmoid": (MLP(layers=layers, activation="sigmoid", seed=seed), lr_sigmoid),
    }

    # Measure initial Layer-1 weight gradient norm on the same batch (vanishing-gradient check).
    probe_x = dataset.train_images[:batch_size]
    probe_y = one_hot(dataset.train_labels[:batch_size])
    init_grad_norms: dict[str, float] = {}
    for name, (model, _) in models.items():
        _, cache = model.forward(probe_x)
        grads = model.backward(cache, probe_y)
        init_grad_norms[name] = float(np.linalg.norm(grads.dW[0]))

    histories: dict[str, list[tuple[int, float, float, float]]] = {}
    timings: dict[str, float] = {}
    for name, (model, lr) in models.items():
        t0 = time.perf_counter()
        histories[name] = train_mlp(
            model,
            dataset,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            seed=seed,
            verbose=False,
        )
        timings[name] = time.perf_counter() - t0

    print(
        f"Side-by-side comparison: {' -> '.join(str(n) for n in layers)} "
        f"({models['relu'][0].num_parameters:,} params, batch={batch_size}, seed={seed})"
    )
    print(
        f"Initial ||dW1|| (layer 1 gradient norm): "
        f"relu={init_grad_norms['relu']:.4f} vs sigmoid={init_grad_norms['sigmoid']:.4f}"
    )
    print(
        f"{'epoch':>5} | {'relu loss':>9} {'relu acc':>9} | "
        f"{'sigm loss':>9} {'sigm acc':>9}"
    )
    print("-" * 53)
    for epoch_idx in range(epochs + 1):
        _, _, r_loss, r_acc = histories["relu"][epoch_idx]
        _, _, s_loss, s_acc = histories["sigmoid"][epoch_idx]
        print(
            f"{epoch_idx:>5} | {r_loss:>9.4f} {r_acc * 100:>8.2f}% | "
            f"{s_loss:>9.4f} {s_acc * 100:>8.2f}%"
        )
    print("-" * 53)
    print(f"Wall time: relu={timings['relu']:.2f}s (lr={lr_relu}) | sigmoid={timings['sigmoid']:.2f}s (lr={lr_sigmoid})")
    return histories


def show_sample_predictions(model: MLP, dataset: DigitDataset, count: int = 3) -> None:
    """Print ASCII digits and predicted output activations for the first few test examples."""
    print(f"\nSample test predictions (first {count}):")
    for idx in range(min(count, dataset.test_images.shape[0])):
        img = dataset.test_images[idx]
        label = int(dataset.test_labels[idx])
        probs, _ = model.forward(img)
        pred = int(np.argmax(probs[0]))
        status = "OK" if pred == label else "MISS"
        print(f"\n[{status}] true={label} pred={pred} (confidence={probs[0, pred]:.3f})")
        print(render_ascii(img))
        print("activations:", " ".join(f"{d}:{probs[0, d]:.2f}" for d in range(10)))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="3Blue1Brown Chapters 1-4: 784 -> 16 -> 16 -> 10 MLP in NumPy.",
    )
    parser.add_argument(
        "--inspect",
        action="store_true",
        help="Print parameter breakdown, verify NumPy vs PyTorch gradients, and exit.",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Train both ReLU and Sigmoid side by side on the same data and print a comparison table.",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Use offline synthetic 28x28 digits instead of downloading MNIST.",
    )
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--activation",
        choices=("relu", "sigmoid"),
        default="relu",
        help="Hidden-layer activation (default: relu; output layer stays sigmoid for 0..1 MSE).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Learning rate (defaults to 0.5 for relu, 1.5 for sigmoid).",
    )
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument(
        "--hidden",
        type=str,
        default="16,16",
        help="Comma-separated hidden layer sizes (default: 16,16 for 784->16->16->10).",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Override MNIST cache directory (default: vendor/calc/artifacts/mnist).",
    )
    args = parser.parse_args(argv)

    layers = parse_layers(args.hidden) if args.hidden != "16,16" else DEFAULT_LAYERS
    lr = args.lr if args.lr is not None else (0.5 if args.activation == "relu" else 1.5)
    model = MLP(layers=layers, activation=args.activation, seed=args.seed)

    if args.synthetic:
        dataset = make_synthetic_digits(seed=args.seed)
        print(
            f"Loaded synthetic 28x28 digits: "
            f"{dataset.train_images.shape[0]} train / {dataset.test_images.shape[0]} test"
        )
    else:
        dataset = load_mnist(cache_dir=args.cache_dir)
        print(
            f"Loaded MNIST: "
            f"{dataset.train_images.shape[0]:,} train / {dataset.test_images.shape[0]:,} test"
        )

    if args.compare:
        compare_activations(
            layers,
            dataset,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr_relu=args.lr if args.lr is not None else 0.5,
            lr_sigmoid=args.lr if args.lr is not None else 1.5,
            seed=args.seed,
        )
        return 0

    if args.inspect:
        inspect_network(model, dataset)
        return 0

    print(
        f"Training MLP {' -> '.join(str(n) for n in model.layers)} "
        f"(hidden={model.activation}, output=sigmoid, {model.num_parameters:,} params) "
        f"with lr={lr}, batch_size={args.batch_size}"
    )
    train_mlp(
        model,
        dataset,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=lr,
        seed=args.seed,
    )
    show_sample_predictions(model, dataset, count=3)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
