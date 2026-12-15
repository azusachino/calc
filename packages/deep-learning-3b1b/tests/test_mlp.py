"""Deterministic offline tests for the 3b1b 784 -> 16 -> 16 -> 10 MLP."""

from __future__ import annotations

import gzip
import struct
import unittest

import numpy as np

from deep_learning_3b1b.data import (
    make_synthetic_digits,
    parse_idx_images,
    parse_idx_labels,
    render_ascii,
)
from deep_learning_3b1b.mlp import (
    DEFAULT_LAYERS,
    MLP,
    mse_cost,
    one_hot,
    verify_gradients_with_torch,
)
from deep_learning_3b1b.train import compare_activations, parse_layers, train_mlp


class MLPTests(unittest.TestCase):
    def test_default_architecture_has_13002_parameters(self) -> None:
        model = MLP(layers=DEFAULT_LAYERS, seed=42)
        self.assertEqual(model.layers, (784, 16, 16, 10))
        self.assertEqual(model.num_parameters, 13_002)
        self.assertEqual(
            model.layer_param_counts(),
            [
                (784, 16, 12_544, 16),
                (16, 16, 256, 16),
                (16, 10, 160, 10),
            ],
        )

    def test_forward_shapes_and_sigmoid_bounds(self) -> None:
        model = MLP(seed=7)
        rng = np.random.default_rng(7)
        x = rng.uniform(0.0, 1.0, size=(5, 784))
        preds, cache = model.forward(x)

        self.assertEqual(preds.shape, (5, 10))
        self.assertTrue(np.all((preds > 0.0) & (preds < 1.0)))
        self.assertEqual([a.shape for a in cache.activations], [(5, 784), (5, 16), (5, 16), (5, 10)])
        self.assertEqual([z.shape for z in cache.zs], [(5, 16), (5, 16), (5, 10)])

    def test_backprop_matches_pytorch_autograd(self) -> None:
        rng = np.random.default_rng(123)
        x = rng.uniform(0.0, 1.0, size=(6, 784))
        labels = np.array([0, 3, 5, 7, 8, 9], dtype=np.int64)
        targets = one_hot(labels)

        for activation in ("relu", "sigmoid"):
            with self.subTest(activation=activation):
                model = MLP(layers=DEFAULT_LAYERS, activation=activation, seed=123)
                diffs = verify_gradients_with_torch(model, x, targets)
                self.assertLess(diffs["loss_diff"], 1e-12)
                self.assertLess(diffs["max_weight_grad_diff"], 1e-12)
                self.assertLess(diffs["max_bias_grad_diff"], 1e-12)

    def test_backprop_matches_finite_differences(self) -> None:
        model = MLP(layers=(6, 4, 3), seed=99)
        rng = np.random.default_rng(99)
        x = rng.uniform(0.0, 1.0, size=(4, 6))
        targets = one_hot(np.array([0, 1, 2, 1], dtype=np.int64), num_classes=3)

        _, cache = model.forward(x)
        grads = model.backward(cache, targets)

        eps = 1e-6
        for layer_idx, (w, b) in enumerate(zip(model.weights, model.biases, strict=True)):
            for i in range(w.shape[0]):
                for j in range(w.shape[1]):
                    orig = w[i, j]
                    w[i, j] = orig + eps
                    loss_plus = mse_cost(model.forward(x)[0], targets)
                    w[i, j] = orig - eps
                    loss_minus = mse_cost(model.forward(x)[0], targets)
                    w[i, j] = orig
                    num_grad = (loss_plus - loss_minus) / (2.0 * eps)
                    self.assertAlmostEqual(grads.dW[layer_idx][i, j], num_grad, places=6)

            for i in range(b.shape[0]):
                orig = b[i]
                b[i] = orig + eps
                loss_plus = mse_cost(model.forward(x)[0], targets)
                b[i] = orig - eps
                loss_minus = mse_cost(model.forward(x)[0], targets)
                b[i] = orig
                num_grad = (loss_plus - loss_minus) / (2.0 * eps)
                self.assertAlmostEqual(grads.db[layer_idx][i], num_grad, places=6)

    def test_training_converges_on_synthetic_digits(self) -> None:
        dataset = make_synthetic_digits(train_per_class=30, test_per_class=10, seed=1337)
        for activation, lr in (("relu", 0.5), ("sigmoid", 2.0)):
            with self.subTest(activation=activation):
                model = MLP(layers=DEFAULT_LAYERS, activation=activation, seed=1337)
                history = train_mlp(model, dataset, epochs=20, batch_size=16, lr=lr, seed=1337)

                initial_loss = history[0][1]
                final_loss = history[-1][1]
                final_test_acc = history[-1][3]
                self.assertLess(final_loss, initial_loss * 0.4)
                self.assertGreater(final_test_acc, 0.85)


class DataTests(unittest.TestCase):
    def test_idx_parsers_round_trip(self) -> None:
        raw_pixels = bytes([0, 255] + [128] * (784 - 2))
        img_header = struct.pack(">IIII", 2051, 1, 28, 28)
        imgs = parse_idx_images(gzip.compress(img_header + raw_pixels))
        self.assertEqual(imgs.shape, (1, 784))
        self.assertAlmostEqual(imgs[0, 0], 0.0)
        self.assertAlmostEqual(imgs[0, 1], 1.0)

        lbl_header = struct.pack(">II", 2049, 3)
        lbls = parse_idx_labels(gzip.compress(lbl_header + bytes([7, 2, 1])))
        np.testing.assert_array_equal(lbls, np.array([7, 2, 1], dtype=np.int64))

    def test_ascii_renderer_and_parse_layers(self) -> None:
        dataset = make_synthetic_digits(train_per_class=2, test_per_class=1, seed=0)
        art = render_ascii(dataset.train_images[0], downsample=2)
        lines = art.splitlines()
        self.assertEqual(len(lines), 14)
        self.assertTrue(all(len(line) == 14 for line in lines))
        self.assertEqual(parse_layers("32,16"), (784, 32, 16, 10))
        self.assertEqual(parse_layers(""), (784, 10))

    def test_compare_activations_runs_both_variants(self) -> None:
        dataset = make_synthetic_digits(train_per_class=10, test_per_class=5, seed=7)
        histories = compare_activations(
            DEFAULT_LAYERS,
            dataset,
            epochs=2,
            batch_size=16,
            seed=7,
        )
        self.assertEqual(set(histories.keys()), {"relu", "sigmoid"})
        self.assertEqual(len(histories["relu"]), 3)
        self.assertEqual(len(histories["sigmoid"]), 3)


if __name__ == "__main__":
    unittest.main()
