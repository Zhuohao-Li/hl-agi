"""Build the local Accelerate backend and score planar CIFAR images in batches."""

import ctypes as ct
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

NATIVE = Path(__file__).with_name("native")
FLAGS = ["-std=c++17", "-O3", "-DACCELERATE_NEW_LAPACK", "-framework", "Accelerate"]
MODEL_BYTES = 1_616_308


def build(*sources: str) -> ct.CDLL:
    if sys.platform != "darwin":
        raise RuntimeError("This backend needs macOS, Accelerate and Xcode Command Line Tools")
    with TemporaryDirectory() as folder:
        output = Path(folder) / "cifar.dylib"
        subprocess.run(
            ["clang++", *FLAGS, "-dynamiclib", *[NATIVE / s for s in sources], "-o", output],
            check=True,
        )
        return ct.CDLL(str(output))


def check_images(images: np.ndarray) -> None:
    if images.dtype != np.uint8 or images.ndim != 4 or images.shape[1:] != (3, 32, 32):
        raise ValueError("Expected uint8 images of shape (N, 3, 32, 32)")
    if not len(images):
        raise ValueError("Empty image batch")


class Rules:
    def __init__(self, model: bytes):
        if len(model) != MODEL_BYTES:
            raise ValueError(f"Expected {MODEL_BYTES} model bytes")
        self.model = model
        self.classify = build("inference.cpp").classify
        self.classify.argtypes = [
            ct.c_char_p,
            ct.c_size_t,
            ct.c_void_p,
            ct.c_int,
            ct.c_int,
            ct.c_void_p,
        ]
        self.classify.restype = ct.c_int

    def scores(self, images: np.ndarray, jobs: int = 1, views: int = 6, progress=None):
        check_images(images)
        if not 1 <= views <= 6 or not 1 <= jobs <= 16:
            raise ValueError("Use 1–6 views and 1–16 workers")
        images = np.ascontiguousarray(images)
        scores = np.empty((len(images), 100), dtype=np.int32)
        batch = 32

        def worker(first: int) -> int:
            count = min(batch, len(images) - first)
            status = self.classify(
                self.model,
                len(self.model),
                images[first:].ctypes.data,
                count,
                views,
                scores[first:].ctypes.data,
            )
            if status:
                raise RuntimeError(f"Native scoring error {status}")
            return first + count

        with ThreadPoolExecutor(jobs) as pool:
            for end in pool.map(worker, range(0, len(images), batch)):
                if progress:
                    progress(end)
        return scores
