"""Learn local patch projections and cache five-bit voting alternatives from train.bin."""

import argparse
import ctypes as ct
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .data import CACHE, development_mask, load
from .runtime import build, check_images

FOLDER = CACHE / "rules"
OPTIONS = FOLDER / "options.npy"
CALIBRATION = FOLDER / "calibration.npz"
PAGES = 289


def bf16(array):
    bits = np.ascontiguousarray(array, dtype=np.float32).view(np.uint32)
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype("<u2")


def projection(rows):
    # Uncentered PCA on the same 256-dimensional windows used for scoring.
    second = np.dot(rows.T, rows) / len(rows)
    values, vectors = np.linalg.eigh(second.astype(np.float64))
    scale = np.sqrt(np.maximum(values, 0) + 0.04 * values.mean() + 1e-6 / len(rows))
    return bf16((vectors / scale).T[::-1][:224])


def learn_bases(lib, images):
    check_images(images)
    images = np.ascontiguousarray(images)
    extract = lib.samples
    extract.argtypes = [ct.c_void_p, ct.c_int, ct.c_int, ct.c_void_p]
    rows = np.empty((len(images) * 121, 256), np.float32)
    result = []
    for material in range(4):
        if extract(images.ctypes.data, len(images), material, rows.ctypes.data):
            raise RuntimeError("Could not sample training patches")
        result.append(projection(rows))
    return np.stack(result)


def prices(projections):
    # Estimate dispersion per 1024-column page, using only training images.
    variance = np.var(projections, axis=1, dtype=np.float64).mean(axis=(1, 2))
    return (1024 * 1.3 / np.sqrt((variance + 1e-12) * 64 * PAGES)).astype("<f4")


def encode(images, jobs, path=OPTIONS, calibration=CALIBRATION):
    check_images(images)
    images = np.ascontiguousarray(images)
    if not 1 <= jobs <= 16:
        raise ValueError("Use 1–16 workers")
    if len(images) < 512:
        raise ValueError("Calibration requires at least 512 training images")
    lib = build("measure.cpp")
    basis = learn_bases(lib, images[:256])
    expanded = (basis.astype(np.uint32) << 16).view(np.float32)
    run = lib.measure
    run.argtypes = [ct.c_void_p, ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_size_t]
    start = time.monotonic()

    def measure(batch, output, scales=None):
        def worker(i):
            n = min(32, len(batch) - i)
            if run(
                batch[i:].ctypes.data,
                n,
                expanded.ctypes.data,
                None if scales is None else scales.ctypes.data,
                output[:, i:].ctypes.data,
                output.shape[1],
            ):
                raise RuntimeError(f"Encoding failed at row {i}")
            return i + n

        with ThreadPoolExecutor(jobs) as pool:
            for done in pool.map(worker, range(0, len(batch), 32)):
                if done % 2048 == 0 or done == len(batch):
                    print(f"{done}/{len(batch)} in {time.monotonic() - start:.1f}s", flush=True)

    # Calibrate on a training-only prefix shared by both fitting splits.
    sample = np.empty((PAGES, 512, 64, 16), np.float32)
    measure(images[:512], sample)
    scales = prices(sample)
    del sample
    tmp = path.with_suffix(".partial.npy")
    options = np.lib.format.open_memmap(tmp, "w+", np.int8, (PAGES, len(images), 64, 16))
    measure(images, options, scales)
    options.flush()
    del options
    np.savez(calibration, basis=basis, scales=scales)
    tmp.replace(path)


def training_order(labels):
    mask = development_mask(labels)
    return np.r_[np.flatnonzero(~mask), np.flatnonzero(mask)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, choices=range(1, 17), default=8)
    args = parser.parse_args()
    FOLDER.mkdir(parents=True, exist_ok=True)
    images, labels = load("train")
    encode(np.ascontiguousarray(images[training_order(labels)]), args.jobs)


if __name__ == "__main__":
    main()
