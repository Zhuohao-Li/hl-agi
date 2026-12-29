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


FEATURES = {"color": color, "edges": edges}


def scores(images: np.ndarray, weights: np.ndarray, variant: str) -> np.ndarray:
    features = FEATURES[variant](images)
    values = np.dot(features, weights[:-1]) + weights[-1]
    if not np.isfinite(values).all():
        raise ValueError("Non-finite class score")
    return values


def predict(images: np.ndarray, weights: np.ndarray, variant: str) -> np.ndarray:
    return scores(images, weights, variant).argmax(axis=1)
