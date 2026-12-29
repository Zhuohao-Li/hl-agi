"""Fit a discrete vote table and freeze it before reading any test images."""

import argparse
import hashlib
import time

import numpy as np

from .data import load
from .encode import CALIBRATION, FOLDER, OPTIONS, PAGES, training_order
from .learner import fit, scores
from .runtime import MODEL_BYTES, Rules


def serialize(basis, scales, bias, codes) -> bytes:
    if basis.shape != (4, 224, 256) or basis.dtype != np.uint16:
        raise ValueError("Expected four 224x256 BF16 projections")
    if scales.shape != (PAGES,) or not np.isfinite(scales).all() or np.any(scales <= 0):
        raise ValueError("Invalid page scale")
    if bias.shape != (100,) or bias.dtype != np.int32:
        raise ValueError("Expected one integer bias per class")
    if codes.shape != (PAGES, 64, 100) or codes.dtype != np.uint8 or codes.max() >= 32:
        raise ValueError("Expected 5-bit choices")
    tiles = basis.reshape(4, 7, 32, 8, 32).transpose(0, 1, 3, 2, 4)
    bits = (codes.reshape(-1, 1) >> np.arange(5, dtype=np.uint8)) & 1
    votes = np.packbits(bits.ravel(), bitorder="little")
    packed = b"".join(
        [
            tiles.astype("<u2").tobytes(),
            scales.astype("<f4").tobytes(),
            bias.astype("<i4").tobytes(),
            votes.tobytes(),
        ]
    )
    assert len(packed) == MODEL_BYTES
    return packed


def run(test: bool, jobs: int):
    split = "test" if test else "dev"
    train_size = 50_000 if test else 45_000
    images, labels = load("train")
    order = training_order(labels)
    x = np.load(OPTIONS, mmap_mode="r", allow_pickle=False)
    if x.shape != (PAGES, len(labels), 64, 16):
        raise ValueError("Rebuild the options using python -m experiments.cifar.encode")
    start = time.monotonic()

    def report(epoch, page, accepted, bits, correct):
        if page % 64 == 0 or page == PAGES:
            print(
                f"pass={epoch} page={page} train={correct}/{train_size} "
                f"bits={bits:.5f} elapsed={time.monotonic() - start:.1f}s",
                flush=True,
            )

    codes, bias = fit(x[:, :train_size], labels[order[:train_size]], callback=report)
    with np.load(CALIBRATION, allow_pickle=False) as cal:
        data = serialize(cal["basis"], cal["scales"], bias, codes)
    model_path = FOLDER / f"local-{split}.bin"
    model_path.write_bytes(data)
    print(f"{split} bytes={len(data)} sha256={hashlib.sha256(data).hexdigest()}", flush=True)

    model = Rules(model_path.read_bytes())
    # Catch feature-order, binary layout or calibration mismatches before scoring.
    probe = model.scores(images[order[:8]])
    np.testing.assert_array_equal(probe, scores(x[:, :8], codes, bias))
    if test:
        query, truth = load("test")

        def progress(n):
            if n % 1024 == 0 or n == len(query):
                print(f"{n}/{len(query)} in {time.monotonic() - start:.1f}s", flush=True)

        logits = model.scores(query, jobs, progress=progress)
    else:
        logits = scores(x[:, train_size:], codes, bias)
        truth = labels[order[train_size:]]
    prediction = logits.argmax(axis=1).astype(np.uint8)
    np.save(FOLDER / f"local-{split}.npy", prediction, allow_pickle=False)
    print(
        f"{split}: {np.count_nonzero(prediction == truth)}/{len(truth)} "
        f"({np.mean(prediction == truth):.2%})",
        flush=True,
    )
    print("Prediction SHA-256", hashlib.sha256(prediction.tobytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", action="store_true", help="Refit on all training examples")
    parser.add_argument("--jobs", type=int, choices=range(1, 17), default=8)
    args = parser.parse_args()
    run(args.test, args.jobs)
