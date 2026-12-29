"""Single-file, continuous speech decoder. Only NumPy is required."""

import struct
import sys
import wave
import zlib
from pathlib import Path

import numpy as np


def read_wav(path):
    with wave.open(str(path)) as wav:
        channels, width, rate, count, *_ = wav.getparams()
        if (channels, width) != (1, 2) or rate not in (8000, 16000):
            raise ValueError("Expected mono PCM16 at 8 or 16 kHz")
        x = np.frombuffer(wav.readframes(count), "<i2").astype(float) / 32768
    if len(x) != count or count < rate // 40:
        raise ValueError("Incomplete or short audio")
    if rate == 16000:
        kernel = np.sinc(0.92 * 8000 / rate * np.arange(-16, 17))
        kernel *= np.hamming(33)
        x = np.convolve(np.pad(x, 16, mode="edge"), kernel / kernel.sum(), "valid")
        x = x[: 2 * round(count / 2) : 2]
    return x.clip(-1, 1).astype("f")


def delta(x):
    z = np.pad(x, ((2, 2), (0, 0)), "edge")
    return (z[3:-1] - z[1:-3] + 2 * (z[4:] - z[:-4])) / 10


def features(samples, score):
    x = np.array(samples, "f", copy=True)
    if len(x) < 200:
        raise ValueError("Need at least 25 ms of audio")
    x -= x.mean()
    x[1:] -= 0.97 * x[:-1]
    cuts = np.lib.stride_tricks.sliding_window_view(x, 200)[::80]
    power = abs(np.fft.rfft(cuts * np.hamming(200).astype("f"), 256)) ** 2
    level = np.log(power.sum(1) + 1e-8)
    hz = np.fft.rfftfreq(256, 1 / 8000)[:, None]
    edges = 700 * np.expm1(np.linspace(np.log1p(60 / 700), np.log1p(3950 / 700), 28))
    dct = np.cos((np.arange(26)[:, None] + 0.5) * np.arange(1, 13) * np.pi / 26)

    def warped(step):
        freq = hz + step / 20 * np.minimum(hz, 4000 - hz)
        ramp = (freq - edges[:-1]) / np.diff(edges)
        mel = np.maximum(0, np.minimum(ramp[:, :-1], 1 - ramp[:, 1:]))
        bands = np.log(np.dot(power, mel.astype("f")) + 1e-8)
        static = np.column_stack((level, np.dot(bands, dct.astype("f"))))
        slope = delta(static)
        x = np.column_stack((static, slope, delta(slope)))
        return ((x - x.mean(0)) / (x.std(0) + 1e-3)).astype("f")

    # Select one vocal-tract warp for the entire recording.
    if score is None:
        return warped(0)
    choices = map(warped, (0, -1, 1, -2, 2, -3, 3))
    return min(choices, key=lambda x: score(x).min(1).mean())


def emissions(x, mean, variance, weight):
    """Best Gaussian per frame and state. Arrays are component-major."""
    x, mean, variance, weight = map(np.float32, (x, mean, variance, weight))
    params = np.concatenate((0.5 / variance, -mean / variance), axis=-1)
    bias = 0.5 * (mean * mean / variance + np.log(variance)).sum(-1) - np.log(weight)
    terms = np.column_stack((x * x, x))
    cost = np.dot(terms, params.reshape(-1, terms.shape[1]).T)
    cost = cost.reshape(len(x), *bias.shape)
    cost += bias
    return cost.min(1)


def decode(cost, words, penalty):
    # Share state prefixes. Node 0 emits silence or accepts a completed word.
    edges, ends = {}, []
    for word in words:
        node = 0
        for sound in word:
            node = edges.setdefault((node, sound), len(edges) + 1)
        if not node:
            raise ValueError("Empty word")
        ends.append(node)
    parent, state = np.array([(0, 0), *edges], int).T.copy()
    ends = np.asarray(ends, int)
    best = np.full(len(state), np.inf)
    best[0] = 0
    link = np.zeros(len(state), int)
    history = [None]
    for frame in cost:
        advance = best[parent]
        link = np.where(advance < best, link[parent], link)
        best = np.minimum(best, advance) + frame[state]
        final = best[ends] + penalty
        if len(final):
            word = final.argmin()
            if final[word] < best[0]:
                best[0] = final[word]
                history.append((link[ends[word]], int(word)))
                link[0] = len(history) - 1

    if not np.isfinite(best[0]):
        raise ValueError("No finite path")
    node, result = link[0], []
    while node:
        node, word = history[node]
        result.append(word)
    return result[::-1]


def load(data):
    if not data.startswith((b"HLC1", b"HLC2")):
        raise ValueError("Expected a compact voice")
    raw = zlib.decompress(data[4:])
    lang, size, k, s, d = struct.unpack_from("<2sIHHH", raw)
    if lang not in (b"zh", b"en") or not k or not s or d != 39 or size != 6 + k * s * (d + 1):
        raise ValueError("Invalid acoustic dimensions")
    codes = np.frombuffer(raw, "u1", k * s * d, 12)
    m, v = np.column_stack((codes & 15, codes >> 4)).reshape(2, k, s, d)
    mean = (0.5 * np.sinh(2.4 * np.linspace(-1, 1, 16))).astype("e")[m].astype("f")
    var = np.exp(np.linspace(-2.3, 1, 16).astype("e")[v].astype("f"))
    w = np.frombuffer(raw, "u1", k * s, 12 + len(codes)).reshape(k, s)
    weight = np.exp(-w.astype("f") / 30)
    pos = 6 + size
    params = mean, var, weight / weight.sum(0)
    lookup = {}
    if data.startswith(b"HLC2"):
        count = struct.unpack_from("<H", raw, pos)[0]
        pos += 2
        rows = np.frombuffer(raw, "u1", count * 22, pos).reshape(count, 22)
        pos += count * 22
        ids, neighbors = rows[:, 0], rows[:, 1]
        if not count or not ids.min() or rows[:, :2].max() >= s:
            raise ValueError("Invalid context state")
        lookup = {
            (int(a), int(b)): s + i for i, (a, b) in enumerate(zip(ids, neighbors, strict=True))
        }
        q = rows[:, 2:]
        nibble = np.stack((q & 15, q >> 4), axis=2).reshape(count, 40)[:, :39]
        shift = ((nibble ^ 8).astype("f") - 8) / 10
        params += ((mean[:, ids] + shift, var[:, ids], params[2][:, ids]),)
    labels, words, penalty = [], [], []
    while pos < len(raw):
        n, p, cost = struct.unpack_from("<BBh", raw, pos)
        pos += 4
        labels.append(raw[pos : pos + n].decode())
        pos += n
        path = tuple(3 * i + j for i in raw[pos : pos + p] for j in (1, 2, 3))
        if not n or not p or len(path) != 3 * p or max(path) >= s:
            raise ValueError("Invalid pronunciation")
        if lookup:
            padded = (0, *path, 0)

            def resolve(i, a, padded=padded):
                other = padded[i - 1] if a % 3 == 1 else padded[i + 1] if a % 3 == 0 else 0
                return lookup.get((a, other), lookup.get((a, 0), a))

            path = tuple(resolve(i, a) for i, a in enumerate(path, 1))
        words.append(path)
        penalty.append(cost / 128)
        pos += p
    return lang.decode(), params, labels, words, np.array(penalty)


def predict(model, samples, search=decode):
    _, params, labels, words, penalty = model

    def score(x):
        return emissions(x, *params[:3])

    x = features(samples, score)
    cost = score(x)
    if len(params) > 3:
        # Bound the temporary frame-by-component matrix for larger inventories.
        extra = np.vstack([emissions(x[i : i + 96], *params[3]) for i in range(0, len(x), 96)])
        cost = np.column_stack((cost, extra))
    ids = search(cost, words, penalty)
    return [token for i in ids for token in labels[i].split()]


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit("Usage: listen.py VOICE.hlc FILE.wav [MORE.wav ...]")
    model = load(Path(sys.argv[1]).read_bytes())
    for path in sys.argv[2:]:
        print((" " if model[0] == "en" else "").join(predict(model, read_wav(path))))
