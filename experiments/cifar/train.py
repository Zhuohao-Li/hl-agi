"""Fit on the development split by default. Use --test only after selection."""

import argparse
from pathlib import Path

import numpy as np

from . import policy
from .data import CACHE, development_mask, load


def fit(features: np.ndarray, labels: np.ndarray, classes: int = 100) -> np.ndarray:
    """Solve ridge regression for all classes at once. Keep the bias unpenalized."""
    center = features.mean(axis=0)
    x = features - center
    gram = np.dot(x.T, x)
    gram.flat[:: gram.shape[0] + 1] += 10
    targets = np.eye(classes, dtype=np.float32)[labels]
    w = np.linalg.solve(gram, np.dot(x.T, targets))
    return np.vstack((w, targets.mean(axis=0) - np.dot(center, w)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=policy.FEATURES)
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    variant = args.variant
    images, labels = load("train")
    if args.test:
        query, truth = load("test")
        split = "test"
    else:
        mask = development_mask(labels)
        query, truth = images[mask], labels[mask]
        images, labels = images[~mask], labels[~mask]
        split = "dev"

    def batches(data):
        return (data[i : i + 512] for i in range(0, len(data), 512))

    features = np.vstack([policy.FEATURES[variant](batch) for batch in batches(images)])
    weights = fit(features, labels)
    path = CACHE / f"{variant}-{split}.npy"
    np.save(path, weights, allow_pickle=False)
    saved = np.load(path, allow_pickle=False)
    prediction = np.concatenate([policy.predict(batch, saved, variant) for batch in batches(query)])
    correct = prediction == truth
    source_bytes = Path(policy.__file__).stat().st_size
    weight_bytes = path.stat().st_size
    print(f"{variant} {split}: {correct.sum()}/{len(truth)} ({correct.mean():.2%})")
    print(f"{source_bytes} source + {weight_bytes} weights = {source_bytes + weight_bytes} bytes")
    # Keep paired predictions to diagnose both improvements and regressions on the same examples.
    np.save(CACHE / f"{variant}-{split}-predictions.npy", prediction, allow_pickle=False)
    if not args.test:
        confusion = np.zeros((100, 100), dtype=int)
        np.add.at(confusion, (truth[~correct], prediction[~correct]), 1)
        for slot in np.argsort(-confusion.ravel(), kind="stable")[:5]:
            actual, guessed = divmod(int(slot), 100)
            print(f"class {actual} -> {guessed}: {confusion[actual, guessed]} errors")


if __name__ == "__main__":
    main()
