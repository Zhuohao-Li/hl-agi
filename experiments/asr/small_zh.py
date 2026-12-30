"""Lossless Mandarin 4-gram storage by suffix inheritance.

Every successor of ABC is also a successor of BC. Encode just its rank in
BC's sorted successor list, often zero. The modified Kneser–Ney count of
BCD is exactly the number of ABCD rows with suffix BCD. Only sentence
starts (no left context) and the highest order need explicit counts.
"""

import io
import json
import subprocess
import zlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import kaldi_charlm as lm
from . import kaldi_news

NAME = "suffix.kn"
PRIOR = "prior.xz"
STRIDE = "news.stride"
MAGIC = b"KN4\x01"


def _encode(tables, vocab):
    """Encode sorted, suffix-closed tables produced by kaldi_charlm._counts."""
    base, bos = len(vocab), vocab["<s>"]
    buf = io.BytesIO()

    def write(a):
        # Sorted successor gaps and continuation counts are usually tiny.
        buf.write(np.minimum(a, 255).astype("u1").tobytes())
        buf.write(a[a >= 255].astype("<u4").tobytes())

    prev = tables[0][0]
    buf.write(np.asarray([len(prev), *prev], dtype="<u2").tobytes())
    for n, (keys, counts) in enumerate(tables[1:], 1):
        parents = keys // base
        write(np.bincount(np.searchsorted(prev, parents), minlength=len(prev)))
        suffix = np.searchsorted(prev, keys % base**n)
        # Number the children of each lower-order history from zero.
        hist = prev // base
        starts = np.where(np.r_[True, hist[1:] != hist[:-1]], np.arange(len(prev)), 0)
        ranks = suffix - np.maximum.accumulate(starts)[suffix]
        gaps = ranks.copy()
        gaps[1:] -= (ranks[:-1] + 1) * (parents[1:] == parents[:-1])
        write(gaps)
        write(counts if n == lm.ORDER - 1 else counts[keys // base**n == bos])
        prev = keys
    return zlib.compress(buf.getvalue())


def _decode(data, vocab):
    """Reverse the rank gaps and count distinct predecessors without any text."""
    base, bos = len(vocab), vocab["<s>"]
    buf = io.BytesIO(zlib.decompress(data))

    def read(size, dtype):
        length = size * np.dtype(dtype).itemsize
        raw = buf.read(length)
        if len(raw) != length:
            raise ValueError("Truncated suffix table")
        return np.frombuffer(raw, dtype).astype(np.int64)

    def array(size):
        values = read(size, "u1")
        large = values == 255
        values[large] = read(int(large.sum()), "<u4")
        return values

    prev = read(int(read(1, "<u2")[0]), "<u2")
    tables = []
    initial = np.array([0])  # <s> has neither a predecessor nor a unigram count.
    for n in range(1, lm.ORDER):
        sizes = array(len(prev))
        # Take the prefix sum of (gap + 1), resetting at each new parent.
        offsets = np.cumsum(sizes) - sizes
        ends = np.r_[0, np.cumsum(array(int(sizes.sum())) + 1)]
        history = prev % base ** (n - 1)
        first = np.searchsorted(prev, history * base)
        suffix = ends[1:] + np.repeat(first - ends[offsets], sizes) - 1
        if np.any(suffix >= len(prev)) or not np.array_equal(
            prev[suffix] // base, np.repeat(history, sizes)
        ):
            raise ValueError("Invalid successor rank")
        counts = np.bincount(suffix, minlength=len(prev))
        counts[prev // base ** (n - 1) == bos] = initial
        tables.append((prev.astype(np.uint64), counts))
        prev = np.repeat(prev, sizes) * base + prev[suffix] % base
        initial = array(len(prev) if n == lm.ORDER - 1 else int((prev // base**n == bos).sum()))
    if buf.read(1):
        raise ValueError("Trailing suffix data")
    return [*tables, (prev.astype(np.uint64), initial)]


def pack(root, output, budget=15_000_000, *, news_stride=1):
    """Prepare from local pinned training text, never from evaluation transcripts."""
    root, output = Path(root), Path(output)
    vocab = lm._vocabulary(root)
    for year in kaldi_news.SOURCES if news_stride else ():
        path = kaldi_news.DIRECTORY / f"news.{year}.zh.shuffled.deduped.gz"
        if not path.is_file():
            raise FileNotFoundError(path)
    tables = lm._counts(kaldi_news._corpus(kaldi_news.DIRECTORY, news_stride=news_stride), vocab)
    header = MAGIC + bytes.fromhex(lm._digest(root / lm.WORDS))
    data = header + _encode(tables, vocab)
    # Absence denotes the original full news setting in existing packages.
    marker = f"{news_stride}\n".encode() if news_stride != 1 else b""
    size = len(data) + len(marker)
    if size > budget:
        raise ValueError(f"Mandarin language model needs {size} bytes")
    output.mkdir(parents=True, exist_ok=True)
    for name in (STRIDE, PRIOR):
        if (output / name).exists():
            raise FileExistsError(output / name)
    if marker:
        (output / STRIDE).write_bytes(marker)
    (output / NAME).write_bytes(data)
    return size


def unpack(source, root, bin_dir):
    """Compile a private Kaldi cache after the direct graph has been restored."""
    root, bin_dir = Path(root).resolve(), Path(bin_dir)
    vocab = lm._vocabulary(root)
    data = (Path(source) / NAME).read_bytes()
    header = MAGIC + bytes.fromhex(lm._digest(root / lm.WORDS))
    if not data.startswith(header):
        raise ValueError("Unknown suffix format or incompatible graph vocabulary")
    cache = root.parents[2] / "asr/kaldi_charlm"
    if cache.exists():
        raise FileExistsError(cache)
    tables = _decode(data[len(header) :], vocab)
    prior = Path(source) / PRIOR
    levels = None
    sparse = not tables[-1][1].any()
    if sparse != prior.is_file():
        raise ValueError("Missing or unexpected sparse Mandarin prior")
    if sparse:
        from . import small_zh_prior

        levels = small_zh_prior.levels(tables, vocab, data, prior.read_bytes())
    marker = Path(source) / STRIDE
    stride = int(marker.read_text()) if marker.exists() else 1
    meta = {
        "config": lm._config(root, news_stride=stride, sparse=sparse),
        "ngrams": [len(keys) for keys, _ in tables],
    }
    cache.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=cache.parent) as tmp:
        path = Path(tmp)
        arpa = path / "G.arpa"
        with arpa.open("w", encoding="ascii") as stream:
            lm._write(stream, tables, vocab, levels=levels)
        del tables
        model, old = path / "G.carpa", path / "old.fst"
        subprocess.run(
            [
                bin_dir / "arpa-to-const-arpa",
                f"--bos-symbol={vocab['<s>']}",
                f"--eos-symbol={vocab['</s>']}",
                f"--unk-symbol={vocab['<unk>']}",
                arpa,
                model,
            ],
            check=True,
        )
        arpa.unlink()
        subprocess.run(
            [bin_dir / "fstproject", "--project_type=output", root / lm.OLD / "G.fst", old],
            check=True,
        )
        meta.update(sha256=lm._digest(model), projection=lm._digest(old))
        (path / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
        path.rename(cache)
    return cache
