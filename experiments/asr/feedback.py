"""Bounded pronunciation notes. Empty at startup, updated once per user correction."""

import json
import zlib
from collections import Counter
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

MAGIC = b"HLR1"
LIMIT = 8192


def fingerprint(samples):
    """Level-normalized log band energies and their local change at 10 ms steps."""
    x = np.asarray(samples, dtype=np.float32)
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(x, 100, "reflect"), 201)[::80]
    power = abs(np.fft.rfft(windows * np.hanning(201), 256)) ** 2
    edges = np.geomspace(3, 129, 17).round().astype(int)
    bands = np.log(1e-9 + np.add.reduceat(power, edges[:-1], axis=1))
    bands -= bands.mean(0)
    bands -= bands.mean(1, keepdims=True)
    pad = np.pad(bands, ((2, 2), (0, 0)), "edge")
    delta = (pad[4:] - pad[:-4]) / 2
    return np.column_stack([bands, delta]).clip(-6, 6).astype("f")


class Feedback:
    """Fixed-size voice cues and a small recency list of words and adjacent pairs."""

    def __init__(self, lang):
        if lang not in ("en", "zh"):
            raise ValueError("Expected zh or en")
        self.lang = lang
        self.past = []
        self.cues = {}

    def observe(self, tokens, frames, labels):
        """Associate average bands with aligned sounds. Ignore wildcard frames."""
        if len(frames) != len(labels) or frames.shape[1:] != (32,) or not np.isfinite(frames).all():
            raise ValueError("Invalid aligned frames")
        self.past = (self.past + [" ".join(tokens)])[-80:]
        unique, ids = np.unique(labels, return_inverse=True)
        for i, name in enumerate(unique):
            if name in ("?", "SIL"):
                continue
            chunk = frames[ids == i]
            count, old = self.cues.pop(str(name), (0, np.zeros(32, "f")))
            weight = min(count, 192)
            center = (old * weight + chunk.sum(0)) / (weight + len(chunk))
            # Quantize at every correction so reloading cannot change the next prediction.
            center = np.rint(center * 16).clip(-127, 127).astype("f") / 16
            self.cues[str(name)] = (min(count + len(chunk), 255), center)
        while len(self.cues) > 144:
            del self.cues[next(iter(self.cues))]
        while self.past and self._oversized():
            self.past.pop(0)
        while self.cues and self._oversized():
            del self.cues[next(iter(self.cues))]

    def evidence(self, frames):
        """Negative squared-distance differences. Positive means a closer match."""
        if not self.cues:
            return {}
        counts, centers = zip(*self.cues.values(), strict=True)
        centers = np.stack(centers)
        scores = np.dot(frames, centers.T) - 0.5 * np.square(centers).sum(1)
        scores *= np.minimum(1, np.asarray(counts) / 50)
        return dict(zip(self.cues, scores.T, strict=True))

    def history(self):
        words, pairs = Counter(), Counter()
        for line in self.past:
            parts = line.split()
            words.update(parts)
            pairs.update(pairwise(parts))
        return words, pairs

    def _raw(self):
        names = list(self.cues)
        header = json.dumps(
            [self.lang, self.past, names], ensure_ascii=False, separators=(",", ":")
        ).encode()
        codes = b"".join(
            bytes([n]) + (v * 16).astype("i1").tobytes() for n, v in self.cues.values()
        )
        return header + b"\0" + codes

    def _oversized(self):
        raw = self._raw()
        return len(raw) > 65536 or len(MAGIC) + len(zlib.compress(raw, 9)) > LIMIT

    def dump(self):
        return MAGIC + zlib.compress(self._raw(), 9)

    @classmethod
    def restore(cls, data, lang):
        if not data.startswith(MAGIC) or len(data) > LIMIT:
            raise ValueError("Invalid online notes")
        try:
            stream = zlib.decompressobj()
            raw = stream.decompress(data[len(MAGIC) :], 65536)
            if not stream.eof or stream.unused_data:
                raise ValueError("Incomplete or oversized notes")
            header, codes = raw.split(b"\0", 1)
            language, past, names = json.loads(header)
        except (zlib.error, ValueError) as exc:
            raise ValueError("Unreadable online notes") from exc
        if (
            language != lang
            or not isinstance(past, list)
            or not isinstance(names, list)
            or len(past) > 80
            or len(names) > 144
            or not all(isinstance(t, str) for t in past + names)
            or len(codes) != len(names) * 33
        ):
            raise ValueError("Invalid notes or wrong language")
        obj = cls(lang)
        obj.past = past
        for i, key in enumerate(names):
            vector = np.frombuffer(codes, "i1", 32, 33 * i + 1).astype("f") / 16
            obj.cues[key] = (codes[33 * i], vector)
        return obj

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(exist_ok=True, parents=True)
        with TemporaryDirectory(dir=path.parent) as tmp:
            dest = Path(tmp) / "notes"
            dest.write_bytes(self.dump())
            dest.chmod(0o600)
            dest.replace(path)
