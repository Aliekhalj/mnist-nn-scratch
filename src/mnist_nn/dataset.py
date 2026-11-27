import gzip
import struct
from pathlib import Path

import numpy as np


def load_images(file_path: str | Path) -> np.ndarray:
    """Load images from a compressed MNIST IDX3 file."""

    with gzip.open(file_path, "rb") as file:
        # Read the 16-byte image header.
        magic, num_images, rows, cols = struct.unpack(">IIII", file.read(16))

        if magic != 2051:
            raise ValueError(f"Invalid image file magic number: {magic}")

        # Read the remaining bytes as unsigned 8-bit integers.
        images = np.frombuffer(file.read(), dtype=np.uint8)

    expected_size = num_images * rows * cols

    if images.size != expected_size:
        raise ValueError(
            f"Expected {expected_size} pixels, but found {images.size}"
        )

    return images.reshape(num_images, rows, cols).copy()


def load_labels(file_path: str | Path) -> np.ndarray:
    """Load labels from a compressed MNIST IDX1 file."""

    with gzip.open(file_path, "rb") as file:
        # Read the 8-byte label header.
        magic, num_labels = struct.unpack(">II", file.read(8))

        if magic != 2049:
            raise ValueError(f"Invalid label file magic number: {magic}")

        labels = np.frombuffer(file.read(), dtype=np.uint8)

    if labels.size != num_labels:
        raise ValueError(
            f"Expected {num_labels} labels, but found {labels.size}"
        )

    return labels.copy()


def load_mnist(data_dir: str | Path = "data/raw"):
    """Load the complete MNIST training and test datasets."""

    data_dir = Path(data_dir)

    train_images = load_images(data_dir / "train-images-idx3-ubyte.gz")
    train_labels = load_labels(data_dir / "train-labels-idx1-ubyte.gz")

    test_images = load_images(data_dir / "t10k-images-idx3-ubyte.gz")
    test_labels = load_labels(data_dir / "t10k-labels-idx1-ubyte.gz")

    if len(train_images) != len(train_labels):
        raise ValueError("Training image/label counts do not match")

    if len(test_images) != len(test_labels):
        raise ValueError("Test image/label counts do not match")

    return train_images, train_labels, test_images, test_labels

def prepare_data(images: np.ndarray, labels: np.ndarray):
    """
    Flatten images, normalize pixels, and return column-oriented data.
    """

    X = images.reshape(images.shape[0], -1).astype(np.float32)
    X = X / 255.0

    # Convert from (m, 784) to (784, m).
    X = X.T

    Y = labels.astype(np.int64)

    return X, Y


if __name__ == "__main__":
    X_train, Y_train, X_test, Y_test = load_mnist()

    print("MNIST loaded successfully!")
    print(f"Training images: {X_train.shape}")
    print(f"Training labels: {Y_train.shape}")
    print(f"Test images:     {X_test.shape}")
    print(f"Test labels:     {Y_test.shape}")

    print(f"\nImage dtype: {X_train.dtype}")
    print(f"Pixel range: {X_train.min()} - {X_train.max()}")
    print(f"Label range: {Y_train.min()} - {Y_train.max()}")
