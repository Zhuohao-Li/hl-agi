"""Continuous speech experiment: a compact diagonal-Gaussian phone HMM."""

import re
import zlib
from pathlib import Path

import numpy as np

from .acoustic import RATE, read_wav

CACHE = Path(__file__).resolve().parents[2] / ".cache" / "asr"
D = 39
WINDOW = 200
HOP = 80


def tokens(text: str, lang: str) -> list[str]:
    if lang == "en":
        return re.findall(r"[a-z]+(?:'[a-z]+)*", text.lower().replace("’", "'"))
    if lang == "zh":
        return [c for c in text.lower() if c.isalnum()]
    raise ValueError("Expected en or zh")


def edits(reference, hypothesis):
    """Unit Levenshtein distance, including all out-of-vocabulary words."""
    row = list(range(len(hypothesis) + 1))
    for i, x in enumerate(reference, 1):
        nxt = [i]
        for j, y in enumerate(hypothesis, 1):
            nxt.append(min(row[j] + 1, nxt[-1] + 1, row[j - 1] + (x != y)))
        row = nxt
    return row[-1]


def _filters(warp):
    hz = np.fft.rfftfreq(256, 1 / RATE)[:, None]
    # Stretch low frequencies while keeping DC and the Nyquist frequency fixed.
    hz += warp * np.minimum(hz, RATE / 2 - hz)
    edges = 700 * np.expm1(np.linspace(np.log1p(60 / 700), np.log1p(3950 / 700), 28))
    sides = (hz - edges[:-1]) / np.diff(edges)
    return np.maximum(0, np.minimum(sides[:, :-1], 1 - sides[:, 1:])).astype("f")


# Try the unwarped spectrum first so ties need no adjustment.
MELS = tuple(_filters(step / 20) for step in (0, -1, 1, -2, 2, -3, 3))
DCT = np.cos((np.arange(26)[:, None] + 0.5) * np.arange(1, 13) * np.pi / 26).astype("f")


def _delta(x):
    z = np.pad(x, ((2, 2), (0, 0)), mode="edge")
    return (z[3:-1] - z[1:-3] + 2 * (z[4:] - z[:-4])) / 10


def _cepstra(power, level, mel):
    bands = np.log(np.dot(power, mel) + 1e-8)
    static = np.column_stack((level, np.dot(bands, DCT)))
    delta = _delta(static)
    x = np.column_stack((static, delta, _delta(delta)))
    result = ((x - x.mean(axis=0)) / (x.std(axis=0) + 1e-3)).astype("f")
    if not np.isfinite(result).all():
        raise ValueError("Non-finite speech features")
    return result


def frames(samples, emissions=None):
    """Return 13 coefficients and their first and second temporal derivatives.

    Given a fitted model's emissions, estimate one vocal-tract length warp
    per utterance by the mean cost of the best state in each frame. The
    initial fit uses the unwarped spectrum and requires no prior model.
    """
    if len(samples) < WINDOW:
        raise ValueError("Speech segment is shorter than 25 milliseconds")
    x = np.asarray(samples, np.float32).copy()
    x -= x.mean()
    x[1:] -= 0.97 * x[:-1]
    cuts = np.lib.stride_tricks.sliding_window_view(x, WINDOW)[::HOP]
    windowed = cuts * np.hamming(WINDOW).astype("f")
    power = np.abs(np.fft.rfft(windowed, 256)) ** 2
    level = np.log(np.sum(power, axis=1) + 1e-8)
    if emissions is None:
        return _cepstra(power, level, MELS[0])
    candidates = (_cepstra(power, level, mel) for mel in MELS)
    return min(candidates, key=lambda features: emissions(features).min(axis=1).mean())


class Emissions:
    """Precompute the quadratic cost for each phone state, dropping shared constants."""

    def __init__(self, mean, variance):
        self.weight = (0.5 / variance).astype("f")
        self.linear = (-mean / variance).astype("f")
        self.offset = (0.5 * np.sum(mean * mean / variance + np.log(variance), axis=1)).astype("f")

    def __call__(self, x):
        cost = np.dot(x * x, self.weight.T) + np.dot(x, self.linear.T) + self.offset
        if not np.isfinite(cost).all():
            raise ValueError("Non-finite state costs")
        return cost


class Speech:
    def __init__(self, lang, phones, entries, mean=None, variance=None, *, mixture=None):
        self.lang = lang
        self.phones = phones
        self.entries = entries  # spelling, sequence of phone IDs, training count
        self.words = [tuple(1 + p * 3 + k for p in seq for k in range(3)) for _, seq, _ in entries]
        counts = np.array([n for _, _, n in entries], dtype=float)
        self.prior = np.log(counts.sum() / counts)
        self.mean = mean
        self.variance = variance
        if mixture is not None:
            if mixture.d != D or mixture.s != 1 + 3 * len(phones):
                raise ValueError("Mixture and phone inventory differ")
            self.emissions = mixture
        else:
            self.emissions = Emissions(mean, variance)

    def predict(self, x, insertion=15.0, lm=3.0):
        from .decode import decode

        ids = decode(self.emissions(x), self.words, insertion + lm * self.prior)
        return [self.entries[i][0] for i in ids]

    def recognize(self, path):
        x = frames(read_wav(path), self.emissions)
        return (" " if self.lang == "en" else "").join(self.predict(x))

    def dump(self):
        from .mixture import Mixture

        # One byte per mean and log variance. Word pronunciations use one
        # byte per phone, with the training lexicon compressed losslessly.
        out = bytearray(self.lang.encode() + bytes([len(self.phones)]))
        if isinstance(self.emissions, Mixture):
            header = b"HLG1"
            raw = self.emissions.dump()
            out.extend(len(raw).to_bytes(4, "little") + raw)
        else:
            header = b"HLS1"
            mq = np.rint(self.mean * 40).clip(-127, 127).astype(np.int8)
            vq = np.rint(np.log(self.variance) * 48).clip(-127, 127).astype(np.int8)
            out.extend(mq.tobytes())
            out.extend(vq.tobytes())
        for word, pronunciation, count in self.entries:
            out.extend(word.encode() + b"\0")
            out.extend(
                count.to_bytes(4, "little") + bytes([len(pronunciation)]) + bytes(pronunciation)
            )
        return header + zlib.compress(out, 9)

    @classmethod
    def load(cls, data):
        if not data.startswith((b"HLS1", b"HLG1")):
            raise ValueError("Expected a compact speech model")
        raw = zlib.decompress(data[4:])
        lang, n = raw[:2].decode(), raw[2]
        mixture = mean = variance = None
        if data.startswith(b"HLG1"):
            from .mixture import Mixture

            pos = 7 + int.from_bytes(raw[3:7], "little")
            mixture = Mixture.load(raw[7:pos])
        else:
            size = (1 + n * 3) * D
            params = np.frombuffer(raw, dtype=np.int8, offset=3, count=2 * size).reshape(2, -1, D)
            mean, variance = params[0].astype("f") / 40, np.exp(params[1].astype("f") / 48)
            pos = 3 + 2 * size
        entries = []
        while pos < len(raw):
            end = raw.index(b"\0", pos)
            word = raw[pos:end].decode()
            count = int.from_bytes(raw[end + 1 : end + 5], "little")
            pos = end + 6
            seq = tuple(raw[pos : pos + raw[pos - 1]])
            if not seq or max(seq) >= n or len(seq) != raw[pos - 1] or not count:
                raise ValueError("Invalid word entry")
            entries.append((word, seq, count))
            pos += len(seq)
        return cls(lang, range(n), entries, mean, variance, mixture=mixture)
