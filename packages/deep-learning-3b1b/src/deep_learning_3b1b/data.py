"""MNIST IDX loader, offline synthetic 28x28 digits, and ASCII visualization."""

from __future__ import annotations

import gzip
import struct
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

MNIST_FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}

MNIST_MIRRORS = (
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
)

# 7x5 bitmap templates scaled into 28x28 grids for fast, deterministic offline tests.
_DIGIT_TEMPLATES: dict[int, tuple[str, ...]] = {
    0: (
        " ### ",
        "#   #",
        "#  ##",
        "# # #",
        "##  #",
        "#   #",
        " ### ",
    ),
    1: (
        "  #  ",
        " ##  ",
        "  #  ",
        "  #  ",
        "  #  ",
        "  #  ",
        " ### ",
    ),
    2: (
        " ### ",
        "#   #",
        "    #",
        "  ## ",
        " #   ",
        "#    ",
        "#####",
    ),
    3: (
        " ### ",
        "#   #",
        "    #",
        "  ## ",
        "    #",
        "#   #",
        " ### ",
    ),
    4: (
        "   # ",
        "  ## ",
        " # # ",
        "#  # ",
        "#####",
        "   # ",
        "   # ",
    ),
    5: (
        "#####",
        "#    ",
        "#### ",
        "    #",
        "    #",
        "#   #",
        " ### ",
    ),
    6: (
        " ### ",
        "#    ",
        "#### ",
        "#   #",
        "#   #",
        "#   #",
        " ### ",
    ),
    7: (
        "#####",
        "    #",
        "   # ",
        "  #  ",
        " #   ",
        " #   ",
        " #   ",
    ),
    8: (
        " ### ",
        "#   #",
        "#   #",
        " ### ",
        "#   #",
        "#   #",
        " ### ",
    ),
    9: (
        " ### ",
        "#   #",
        "#   #",
        " ####",
        "    #",
        "    #",
        " ### ",
    ),
}


@dataclass(frozen=True)
class DigitDataset:
    """Train/test split of flattened 28x28 grayscale images in [0, 1]."""

    train_images: NDArray[np.float64]  # (N_train, 784)
    train_labels: NDArray[np.int64]  # (N_train,)
    test_images: NDArray[np.float64]  # (N_test, 784)
    test_labels: NDArray[np.int64]  # (N_test,)


def default_cache_dir() -> Path:
    """Return vendor/calc/artifacts/mnist (already gitignored by calc)."""
    # src/deep_learning_3b1b/data.py -> packages/deep-learning-3b1b -> packages -> calc root
    calc_root = Path(__file__).resolve().parents[4]
    return calc_root / "artifacts" / "mnist"


def parse_idx_images(raw_gz: bytes) -> NDArray[np.float64]:
    """Parse a gzipped IDX3 image file into float64 array of shape (N, 784) in [0, 1]."""
    payload = gzip.decompress(raw_gz)
    magic, count, rows, cols = struct.unpack(">IIII", payload[:16])
    if magic != 2051:
        raise ValueError(f"Expected IDX3 magic 2051, got {magic}.")
    pixels = np.frombuffer(payload, dtype=np.uint8, offset=16)
    expected = count * rows * cols
    if pixels.size != expected:
        raise ValueError(f"Expected {expected} pixel bytes, got {pixels.size}.")
    return pixels.reshape(count, rows * cols).astype(np.float64) / 255.0


def parse_idx_labels(raw_gz: bytes) -> NDArray[np.int64]:
    """Parse a gzipped IDX1 label file into int64 array of shape (N,)."""
    payload = gzip.decompress(raw_gz)
    magic, count = struct.unpack(">II", payload[:8])
    if magic != 2049:
        raise ValueError(f"Expected IDX1 magic 2049, got {magic}.")
    labels = np.frombuffer(payload, dtype=np.uint8, offset=8)
    if labels.size != count:
        raise ValueError(f"Expected {count} label bytes, got {labels.size}.")
    return labels.astype(np.int64)


def _download_file(filename: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    last_err: Exception | None = None
    for base_url in MNIST_MIRRORS:
        url = base_url + filename
        try:
            with urllib.request.urlopen(url, timeout=30) as response:
                data = response.read()
            tmp = dest.with_suffix(dest.suffix + ".tmp")
            tmp.write_bytes(data)
            tmp.replace(dest)
            return
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_err = exc
    raise RuntimeError(f"Failed to download {filename} from MNIST mirrors: {last_err}")


def load_mnist(cache_dir: Path | None = None) -> DigitDataset:
    """Load real MNIST (60,000 train / 10,000 test), downloading to cache_dir if absent."""
    target_dir = cache_dir if cache_dir is not None else default_cache_dir()
    paths: dict[str, Path] = {}
    for key, filename in MNIST_FILES.items():
        path = target_dir / filename
        if not path.exists():
            _download_file(filename, path)
        paths[key] = path

    return DigitDataset(
        train_images=parse_idx_images(paths["train_images"].read_bytes()),
        train_labels=parse_idx_labels(paths["train_labels"].read_bytes()),
        test_images=parse_idx_images(paths["test_images"].read_bytes()),
        test_labels=parse_idx_labels(paths["test_labels"].read_bytes()),
    )


def _render_template_28x28(digit: int) -> NDArray[np.float64]:
    """Scale a 7x5 digit template into a centered 28x28 grayscale image."""
    rows = _DIGIT_TEMPLATES[digit]
    small = np.array([[1.0 if ch == "#" else 0.0 for ch in row] for row in rows], dtype=np.float64)
    # 7x5 scaled by 3x3 -> 21x15, centered inside 28x28.
    scaled = np.repeat(np.repeat(small, 3, axis=0), 3, axis=1)
    canvas = np.zeros((28, 28), dtype=np.float64)
    top = (28 - scaled.shape[0]) // 2
    left = (28 - scaled.shape[1]) // 2
    canvas[top : top + scaled.shape[0], left : left + scaled.shape[1]] = scaled
    return canvas


def make_synthetic_digits(
    train_per_class: int = 40,
    test_per_class: int = 10,
    seed: int = 1337,
) -> DigitDataset:
    """Create a deterministic offline 28x28 digit dataset with random shifts and pixel noise."""
    rng = np.random.default_rng(seed)
    templates = [_render_template_28x28(d) for d in range(10)]

    def build_split(per_class: int) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
        images: list[NDArray[np.float64]] = []
        labels: list[int] = []
        for digit in range(10):
            base = templates[digit]
            for _ in range(per_class):
                dy = int(rng.integers(-2, 3))
                dx = int(rng.integers(-2, 3))
                shifted = np.roll(np.roll(base, dy, axis=0), dx, axis=1)
                noisy = np.clip(shifted + rng.normal(0.0, 0.15, size=(28, 28)), 0.0, 1.0)
                images.append(noisy.reshape(784))
                labels.append(digit)
        order = rng.permutation(len(labels))
        return np.stack(images)[order], np.array(labels, dtype=np.int64)[order]

    train_x, train_y = build_split(train_per_class)
    test_x, test_y = build_split(test_per_class)
    return DigitDataset(
        train_images=train_x,
        train_labels=train_y,
        test_images=test_x,
        test_labels=test_y,
    )


def render_ascii(image_784: NDArray[np.float64], downsample: int = 2) -> str:
    """Render a flattened 28x28 image as ASCII art for terminal inspection."""
    grid = np.asarray(image_784, dtype=np.float64).reshape(28, 28)
    if downsample > 1:
        step = downsample
        grid = grid.reshape(28 // step, step, 28 // step, step).mean(axis=(1, 3))
    palette = " .:-=+*#%@"
    lines: list[str] = []
    for row in grid:
        chars = [palette[min(len(palette) - 1, int(val * (len(palette) - 1)))] for val in row]
        lines.append("".join(chars))
    return "\n".join(lines)
