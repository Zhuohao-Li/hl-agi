"""Offline 8 kHz speech templates. Add --teach TEXT to label or correct a clip."""

import argparse
import struct
import wave
from itertools import accumulate
from math import cos, log, log2, pi, sin, sqrt
from operator import mul
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory


def read_wav(path):
    with wave.open(str(path), "rb") as f:
        if f.getparams()[:3] != (1, 2, 8000):
            raise ValueError("Expected mono 8 kHz 16-bit PCM")
        n = f.getnframes()
        if not 360 <= n <= 48000:
            raise ValueError("Use 45 ms to 6 s of speech")
        return [v / 32768 for v in struct.unpack(f"<{n}h", f.readframes(n))]


def mean(x):
    return sum(x) / len(x)


def variance(x):
    m = mean(x)
    return sum((v - m) ** 2 for v in x) / len(x)


def trim(x):
    power = [variance(x[i : i + 80]) for i in range(0, len(x) - 79, 40)]
    floor = max(1e-10, 0.001 * max(power, default=0))
    active = [40 * i for i, v in enumerate(power) if v > floor]
    if len(active) < 4 or active[-1] + 80 - active[0] < 360:
        raise ValueError("Silent or too short")
    x = x[active[0] : active[-1] + 80]
    m = mean(x)
    peak = max(abs(v - m) for v in x)
    return [(v - m) / peak for v in x] + [0] * (-len(x) % 120)


# Fixed 256-point FFT. Each mel band only stores its nonzero frequency bins.
ORDER = [int(f"{i:08b}"[::-1], 2) for i in range(256)]
ROOTS = [complex(cos(i * pi / 128), -sin(i * pi / 128)) for i in range(128)]
WINDOW = [0.54 - 0.46 * cos(2 * pi * i / 239) for i in range(240)]
EDGES = [760 * (4600 / 760) ** (i / 25) - 700 for i in range(26)]
MEL = [
    [
        (k, min((f - a) / (b - a), (c - f) / (c - b)))
        for k, f in enumerate(i * 31.25 for i in range(129))
        if a < f < c
    ]
    for a, b, c in (EDGES[i : i + 3] for i in range(24))
]
DCT = [[cos((i + 0.5) * j * pi / 24) / sqrt(12) for i in range(24)] for j in range(1, 11)]


def mfcc(frame):
    x = list(map(mul, frame, WINDOW)) + [0] * 16
    z = [x[i] for i in ORDER]
    for half in (1, 2, 4, 8, 16, 32, 64, 128):
        for start in range(0, 256, 2 * half):
            for k in range(half):
                i = start + k
                t = z[i + half] * ROOTS[k * (128 // half)]
                z[i], z[i + half] = z[i] + t, z[i] - t
    power = [abs(v) ** 2 for v in z[:129]]
    bands = [log(1e-6 + sum(power[k] * w for k, w in row)) for row in MEL]
    return [sum(map(mul, row, bands)) for row in DCT]


def period(frame):
    """Pick a normalized autocorrelation peak in the 80–400 Hz range."""
    m = mean(frame)
    x = [v - m for v in frame]
    energy = list(accumulate((v * v for v in x), initial=0))
    corr = {}
    for d in range(19, 102):
        scale = energy[-1 - d] * (energy[-1] - energy[d])
        corr[d] = sum(map(mul, x, x[d:])) / sqrt(scale + 1e-12)
    peaks = [d for d in range(20, 101) if corr[d - 1] < corr[d] >= corr[d + 1]]
    if peaks and max(corr[d] for d in peaks) > 0.5:
        return max(peaks, key=lambda d: corr[d] - 0.001 * d)
    return 0


def features(samples):
    """10 cepstra, relative energy, energy slope and pitch every 15 ms."""
    if len(samples) > 48000:
        raise ValueError("Use at most six seconds")
    x = trim(list(map(float, samples)))
    pre = [x[0]] + [x[i] - 0.95 * x[i - 1] for i in range(1, len(x))]
    rows, energy, periods = [], [], []
    for i in range(0, len(x) - 239, 120):
        frame = x[i : i + 240]
        rows.append(mfcc(pre[i : i + 240]))
        periods.append(period(frame))
        energy.append(log(1e-6 + sum(map(mul, frame, frame)) / 240))
    base = median(filter(bool, periods)) if any(periods) else 1
    for j in range(10):
        column = [r[j] for r in rows]
        offset, scale = 0.6 * mean(column), sqrt(2 + variance(column))
        for row in rows:
            row[j] = (row[j] - offset) / scale
    level = mean(energy)
    for i, row in enumerate(rows):
        a, b = max(0, i - 1), min(len(rows) - 1, i + 1)
        pitch = log2(base / periods[i]) if periods[i] else 0
        row.extend(
            [
                (energy[i] - level) / 3,
                (energy[b] - energy[a]) / (2 * (b - a)),
                max(-1, min(1, pitch)),
            ]
        )
    return [[max(-127, min(127, round(v * 20))) for v in row] for row in rows]


def pack(rows):
    """HLV1 stores 13 coordinates per frame in signed steps of 8, low nibble first."""
    q = [max(0, min(15, round(int(x) / 8) + 8)) for row in rows for x in row]
    q.append(0)
    return bytes(q[i] | q[i + 1] << 4 for i in range(0, len(q) - 1, 2))


def vector(data, n):
    q = [(v - 8) * 8 for b in data for v in (b & 15, b >> 4)][: n * 13]
    for j in range(10):
        offset = 0.8 * mean(q[j::13])
        for i in range(j, n * 13, 13):
            q[i] = round(q[i] - offset)
    return [q[i : i + 13] for i in range(0, n * 13, 13)]


def distance(query, ref):
    """Two-row DTW. Diagonal moves consume two frames, other moves one."""
    norm = [sum(map(mul, y, y)) for y in ref]
    prev = [0] + [float("inf")] * len(ref)
    for x in query:
        xx = sum(map(mul, x, x))
        row = [float("inf")]
        for j, y in enumerate(ref):
            cost = xx + norm[j] - 2 * sum(map(mul, x, y))
            row.append(cost + min(prev[j] + cost, prev[j + 1], row[-1]))
        prev = row
    return prev[-1] / (13 * (len(query) + len(ref)))


def rank(entries, rows, tag=""):
    query = vector(pack(rows), len(rows))
    best = {}
    for word, group, n, data in entries:
        if not tag or tag == group or group.startswith(tag + "-"):
            score = distance(query, vector(data, n))
            best[word] = min(score, best.get(word, score))
    return sorted(best.items(), key=lambda item: (item[1], item[0]))


def check(word, tag, n, data):
    if not word.strip() or len(word) > 80 or len(tag) > 24:
        raise ValueError("Invalid label or tag")
    if not 2 <= n <= 400 or len(data) != (13 * n + 1) // 2:
        raise ValueError("Invalid template")


def load(path):
    if not path.exists():
        return []
    entries = []
    with path.open("rb") as f:
        if f.read(4) != b"HLV1":
            raise ValueError("Unknown dictionary")
        while header := f.read(5):
            if len(header) != 5:
                raise ValueError("Truncated header")
            a, b, n = struct.unpack("<HBH", header)
            item = f.read(a).decode(), f.read(b).decode(), n, f.read((13 * n + 1) // 2)
            check(*item)
            entries.append(item)
    return entries


def teach(path, word, rows, tag=""):
    new = word.strip(), tag.strip(), len(rows), pack(rows)
    check(*new)
    items = [x for x in load(path) if x[2:] != new[2:]]
    same = [x for x in items if x[:2] == new[:2]]
    if len(same) >= 10:
        items.remove(same[0])
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as folder:
        temp = Path(folder) / "voice.bin"
        with temp.open("wb") as f:
            f.write(b"HLV1")
            for label, group, n, data in items + [new]:
                a, b = label.encode(), group.encode()
                f.write(struct.pack("<HBH", len(a), len(b), n) + a + b + data)
        temp.chmod(0o600)
        temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("book", type=Path)
    parser.add_argument("wav")
    parser.add_argument("--teach")
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    try:
        rows = features(read_wav(args.wav))
        if args.teach is not None:
            teach(args.book, args.teach, rows, args.tag)
            print(args.teach.strip())
        else:
            matches = rank(load(args.book), rows, args.tag)
            if not matches:
                parser.error("No examples. Use --teach TEXT first or check --tag")
            print(matches[0][0])
    except (ValueError, OSError, wave.Error, EOFError, struct.error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
