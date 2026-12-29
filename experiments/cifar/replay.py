"""Recompute all test predictions with the published five-bit rules."""

import argparse
import hashlib
import time

import numpy as np

from . import published
from .data import CACHE, load
from .runtime import Rules


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=8, choices=range(1, 17))
    args = parser.parse_args()
    images, labels = load("test")
    model = Rules(published.weights().read_bytes())
    start = time.monotonic()

    def progress(n):
        if n % 512 == 0 or n == len(images):
            print(f"{n}/{len(images)} in {time.monotonic() - start:.1f}s", flush=True)

    scores = model.scores(images, jobs=args.jobs, progress=progress)
    prediction = scores.argmax(axis=1).astype(np.uint8)
    path = CACHE / "rules" / "replay.npy"
    np.save(path, prediction, allow_pickle=False)
    print(
        f"Top-1 {np.sum(prediction == labels)}/{len(labels)} ({np.mean(prediction == labels):.2%})"
    )
    print("Prediction SHA-256", hashlib.sha256(prediction.tobytes()).hexdigest())

    # The grader is deliberately separate from inference.
    reference = published.predictions()
    print("Matches", np.sum(prediction == reference), "of", len(reference))
    print("Corrected", np.sum((prediction == labels) & (reference != labels)))
    print("Regressed", np.sum((prediction != labels) & (reference == labels)))


if __name__ == "__main__":
    main()
