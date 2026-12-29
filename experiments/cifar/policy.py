"""Standalone inference from channel-first CIFAR-100 images and stored ridge weights."""

import numpy as np


def color(images: np.ndarray) -> np.ndarray:
    """Use the RGB means in a 4 × 4 grid, each scaled into [-1, 1]."""
    cells = images.reshape(-1, 3, 4, 8, 4, 8).mean(axis=(3, 5), dtype=np.float32)
    return cells.reshape(len(images), -1) / 127.5 - 1


def edges(images: np.ndarray) -> np.ndarray:
    """Preserve shape using local histograms of eight edge orientations."""
    import cv2

    hog = cv2.HOGDescriptor((32, 32), (16, 16), (8, 8), (8, 8), 8)
    descriptors = [hog.compute(np.ascontiguousarray(rgb)) for rgb in images.transpose(0, 2, 3, 1)]
    return np.hstack((color(images), np.stack(descriptors).reshape(len(images), -1)))


def _histogram(indices: np.ndarray, bins: int) -> np.ndarray:
    """Square-root frequencies, keeping the images in the batch disjoint."""
    offsets = np.arange(len(indices), dtype=np.int32)[:, None, None] * bins
    counts = np.bincount((offsets + indices).ravel(), minlength=len(indices) * bins)
    area = indices.shape[1] * indices.shape[2]
    return np.sqrt(counts.reshape(-1, bins).astype(np.float32) / area)


def palette(images: np.ndarray) -> np.ndarray:
    """Retain multiple distinct colors even when the average color is identical."""
    r, g, b = (images >> 5).astype(np.int32).transpose(1, 0, 2, 3)
    colors = _histogram(64 * r + 8 * g + b, 512)
    return np.hstack((edges(images), colors))


def texture(images: np.ndarray) -> np.ndarray:
    """Describe local contrast with a histogram of eight-neighbor binary patterns."""
    gray = images.mean(axis=1, dtype=np.float32)
    center = gray[:, 1:-1, 1:-1]
    codes = np.zeros_like(center, dtype=np.uint8)
    for y, x in ((0, 0), (0, 1), (0, 2), (1, 2), (2, 2), (2, 1), (2, 0), (1, 0)):
        brighter = gray[:, y : y + 30, x : x + 30] > center
        codes = (codes << 1) | brighter
    return np.hstack((palette(images), _histogram(codes, 256)))


FEATURES = {"color": color, "edges": edges, "palette": palette, "texture": texture}


def scores(images: np.ndarray, weights: np.ndarray, variant: str) -> np.ndarray:
    features = FEATURES[variant](images)
    values = np.dot(features, weights[:-1]) + weights[-1]
    if not np.isfinite(values).all():
        raise ValueError("Non-finite class score")
    return values


def predict(images: np.ndarray, weights: np.ndarray, variant: str) -> np.ndarray:
    return scores(images, weights, variant).argmax(axis=1)
