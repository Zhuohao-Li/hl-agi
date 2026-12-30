"""Build the 16-dimensional English association table from OpenSLR 11 only.

Use build(source, wordfile, temp_dir=scratch) with librispeech-lm-norm.txt.gz
and the expanded English Kaldi words.txt. The C++17/zlib counter needs about
3.8 GB of temporary space. Neither the corpus nor the counter ships at runtime.
"""

import hashlib
import lzma
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

# https://www.openslr.org/resources/11/checksum.md5
SOURCE_SIZE = 1_507_274_412
SOURCE_MD5 = "c83c64c726a1aedfe65f80aa311de402"
SKIP = 160
ANCHORS = 2048


def _count(source, wordfile, work):
    tool = work / "counter"
    cpp = Path(__file__).with_suffix(".cpp")
    subprocess.run(["c++", "-std=c++17", "-O3", cpp, "-lz", "-o", tool], check=True)
    subprocess.run([tool.resolve(), source.resolve(), wordfile.resolve()], cwd=work, check=True)
    rank = np.fromfile(work / "rank", "i4")
    context = np.fromfile(work / "context", "u8")
    pairs = np.memmap(work / "co", mode="r", dtype="u4").reshape(len(context), ANCHORS)
    return rank, context, pairs


def _profiles(context, pairs):
    # The counters are symmetric. An anchor's marginal is also its context total.
    total = float(context.sum())
    anchors = context[SKIP : SKIP + ANCHORS]
    if not total or len(anchors) != ANCHORS:
        raise ValueError("Insufficient training pairs or vocabulary")
    probabilities = anchors / total
    x = np.empty(pairs.shape, "f4")
    for start in range(0, len(context), 1024):
        rows = slice(start, start + 1024)
        expected = np.outer(context[rows], probabilities)
        x[rows] = np.log((pairs[rows] + 4) / (expected + 4))
    x[SKIP:] -= x[SKIP:].mean(axis=0, dtype="f8")
    x -= x.mean(axis=1, keepdims=True)
    x[:SKIP] = 0
    return x / np.linalg.norm(x, axis=1, keepdims=True).clip(1) ** 0.75


def _project(x):
    # Reproduce the original 80-column randomized range finder. Keep just the
    # first 16 directions of its 64-component fit after singular-value scaling.
    p = np.random.default_rng(836).standard_normal((x.shape[1], 80)).astype("f4")
    # Some Accelerate builds flag finite matrix products as floating-point errors.
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        for _ in range(2):
            q = np.linalg.qr(x @ p)[0]
            p = np.linalg.qr(x.T @ q)[0]
        z = x @ p
        values, vectors = np.linalg.eigh(z.T @ z)
        sigma = np.sqrt(values[::-1][:64])
        projected = (z @ vectors[:, ::-1][:, :64]) / sigma**0.5
    return projected[:, :16]


def _encode(rank, projected, wordfile):
    norms = np.linalg.norm(projected, axis=1, keepdims=True)
    scale = np.median(norms)
    if not np.isfinite(norms).all() or scale <= 0:
        raise ValueError("Degenerate association profiles")
    table = np.zeros((len(rank), 16), "i1")
    rows = np.argsort(rank)[: len(projected)]
    table[rows] = np.rint(projected / norms.clip(min=scale * 0.5) * 64).clip(-127, 127)
    digest = hashlib.sha256(wordfile.read_bytes()).digest()
    return b"LSA1" + digest + lzma.compress(table.tobytes(), preset=2)


def build(source, wordfile, *, temp_dir=None) -> bytes:
    """Return quantized word profiles for the given Kaldi word IDs."""
    return tables(source, wordfile, temp_dir=temp_dir)[0]


def tables(source, wordfile, *, temp_dir=None, syntax=None):
    """Count the training text once for topic and optional word-order evidence."""
    source, wordfile = Path(source), Path(wordfile)
    with source.open("rb") as f:
        if (
            source.stat().st_size != SOURCE_SIZE
            or hashlib.file_digest(f, "md5").hexdigest() != SOURCE_MD5
        ):
            raise ValueError("Unexpected OpenSLR 11 normalized training text")
    with TemporaryDirectory(dir=temp_dir) as work:
        rank, context, pairs = _count(source, wordfile, Path(work))
        profiles = _profiles(context, pairs)
        del pairs
        previous = None
        if syntax is not None:
            from . import kaldi_previous_fit

            previous = kaldi_previous_fit.from_tokens(Path(work) / "tokens", rank, syntax, wordfile)
    return _encode(rank, _project(profiles), wordfile), previous
