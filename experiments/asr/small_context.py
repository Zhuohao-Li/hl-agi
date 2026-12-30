"""Learn compact English neighbour lists from the training four-gram."""

import gzip
import lzma
import math
import struct
from tempfile import TemporaryFile

import numpy as np

from . import small_en


def _statistics(archive, words, start):
    ids = {w.casefold().encode(): i for w, i in words.items()}
    fanout = [0] * len(words)
    backoff = np.zeros(len(words), "f4")
    record = struct.Struct("<IIf").pack
    with gzip.open(archive) as f, TemporaryFile() as pairs:
        for line in f:
            if line.startswith(b"\\1-grams:"):
                break
        for line in f:
            if line.startswith(b"\\2-grams:"):
                break
            if line.strip():
                _, w, *bow = line.lower().split()
                idx = ids.get(w)
                if idx is not None and bow:
                    backoff[idx] = float(bow[0]) * math.log(10)
        for line in f:
            if line.startswith(b"\\3-grams:"):
                break
            if not line.strip():
                continue
            fields = line.lower().split()
            a = ids.get(fields[1])
            if a is None:
                continue
            fanout[a] += 1
            b = ids.get(fields[2])
            if b is not None and (a >= start or b >= start):
                pairs.write(record(a, b, float(fields[0]) * math.log(10)))
        pairs.seek(0)
        rows = np.fromfile(pairs, "<u4,<u4,<f4")
    # With absolute discounting, backoff mass scales like fanout / history count.
    count = np.log(np.maximum(1, np.array(fanout, "f4"))) - backoff
    return count, rows["f0"], rows["f1"], rows["f2"]


def _probabilities(states, offsets, costs):
    unigram = np.r_[states[offsets].view("f4"), -costs]
    bow = np.r_[states[offsets + 1].view("f4"), np.zeros_like(costs)]
    missing = np.flatnonzero(offsets < 0)
    unigram[missing] = bow[missing] = np.nan
    return unigram, bow


def pack(archive, lm, words, costs, amount=429431):
    """Read the unexpanded, restored LM, expanded word IDs and new unigram costs."""
    _, states, offsets = small_en._read(lm)
    start = len(offsets)
    if len(words) != start + len(costs):
        raise ValueError("Wrong expansion size")
    count, a, b, lp = _statistics(archive, words, start)
    unigram, bow = _probabilities(states, offsets, costs)
    gain = lp - unigram[b] - bow[a]
    score = count[a] + lp + np.log(np.maximum(gain, 1e-5))
    score[(gain <= 0) | ~np.isfinite(score)] = -np.inf
    if not 0 < amount <= np.isfinite(score).sum():
        raise ValueError("Not enough eligible bigrams")
    keep = np.argsort(-score, kind="stable")[:amount]
    a, b, lp = a[keep], b[keep], lp[keep]
    # Group by rare word. Encode a direction bit and quarter-nat cost per edge.
    right = b >= start
    i, j = np.where(right, b, a), np.where(right, a, b)
    order = np.lexsort((j, i))
    lengths = np.bincount(i - start, minlength=len(costs)).astype("<u4")
    flags = np.rint(np.clip(-4 * lp, 0, 127)).astype("u1") | (right.astype("u1") << 7)
    return lzma.compress(lengths.tobytes() + j[order].tobytes() + flags[order].tobytes())


def _decode(data, start, n):
    buf = lzma.decompress(data)
    lengths = np.frombuffer(buf, "<u4", n)
    count = int(lengths.sum())
    if count == 0 or len(buf) != 4 * n + 5 * count:
        raise ValueError("Invalid edge count")
    i = np.repeat(np.arange(start, start + n), lengths.astype("i8"))
    j = np.frombuffer(buf, "<u4", count, 4 * n)
    flags = np.frombuffer(buf, "u1", count, 4 * (n + count))
    if np.any(j >= start + n):
        raise ValueError("Invalid neighbour ID")
    a, b = np.where(flags >= 128, j, i), np.where(flags >= 128, i, j)
    order = np.lexsort((b, a))
    a, b = a[order], b[order]
    if np.any((np.diff(a) == 0) & (np.diff(b) == 0)):
        raise ValueError("Repeated edge")
    return a, b, -(flags[order] & 127).astype("f8") / 4


def restore(lm, output, costs, data, *, bin_dir=None):
    """Apply either the legacy bigrams or the extended grammar to this exact seed."""
    core = small_en._read(lm)
    if data.startswith(b"CTX4"):
        from . import small_extended

        return small_extended.restore(core, output, costs, data, bin_dir)
    edges = _decode(data, len(core[2]), len(costs))
    head, tail, addr = _pair_blocks(core, costs, edges)
    _write(output, core[0], addr, head, tail)


def _pair_blocks(core, costs, edges):
    """Return writable unigram states, the unchanged subtrees and zero-based addresses."""
    _, states, offsets = core
    start = len(offsets)
    total = start + len(costs)
    a, b, lp = edges
    unigram, _ = _probabilities(states, offsets, costs)
    if not np.all(np.isfinite(unigram[a]) & np.isfinite(unigram[b])):
        raise ValueError("Missing unigram")
    # Calibrate leftover mass for each new history, flooring quantization errors.
    retained = np.bincount(a, weights=np.exp(lp), minlength=total)[start:]
    prior = np.bincount(a, weights=np.exp(unigram[b]), minlength=total)[start:]
    bow = np.log(np.clip((1 - retained) / (1 - prior), 0.01, 1)).astype("<f4")
    old = np.zeros(total, "<i8")
    valid = np.flatnonzero(offsets >= 0)
    old[valid] = 3 + 2 * states[offsets[valid] + 2]
    if not np.array_equal(offsets[valid], (np.cumsum(old) - old)[valid]):
        raise ValueError("Expected breadth-first LM")
    additions = np.bincount(a, minlength=total)
    sizes = old + 2 * additions
    sizes[start:] += 3
    out = np.cumsum(sizes) - sizes
    extra = sizes.sum() - old.sum()
    mem = np.zeros(sizes.sum(), "<i4")
    mem[out[start:]] = (-costs).view("<i4")
    mem[out[start:] + 1] = bow.view("<i4")
    for i in valid:
        pos, dest = offsets[i], out[i]
        block = mem[dest : dest + old[i]]
        block[:] = states[pos : pos + old[i]]
        # Odd codes store twice a relative state offset plus one.
        code = block[4::2]
        code[(code & 1) != 0] += 2 * (extra + pos - dest)
    mem[out[sizes > 0] + 2] += additions[sizes > 0]
    offset = np.arange(len(a)) - (np.cumsum(additions) - additions)[a]
    slots = out[a] + np.where(a >= start, 3, old[a]) + 2 * offset
    mem[slots] = b
    mem[slots + 1] = lp.astype("<f4").view("<i4")
    return mem, states[old.sum() :], np.where(sizes > 0, out, -1).astype("<i4")


def _write(output, info, addr, *blocks):
    length = sum(map(len, blocks))
    if length >= 1 << 30:
        raise ValueError("Expanded table too large for relative offsets")
    with output.open("xb") as f:
        f.write(small_en._HEAD + info + small_en._STATES + struct.pack("<q", length))
        for block in blocks:
            block.tofile(f)
        f.write(small_en._UNIGRAM + struct.pack("<i", len(addr)))
        (addr.astype("<i8") + 1).tofile(f)
        f.write(small_en._END)
