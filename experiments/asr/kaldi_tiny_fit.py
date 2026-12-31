"""Build small arc fallback tables and optional distant topic evidence.

Use from_tokens with the temporary tokens and ranks from the OpenSLR 11
topic counter. Build needs C++17 and zlib, deployment needs only NumPy.
"""

import hashlib
import lzma
import struct
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from experiments.asr import kaldi_syntax, kaldi_topic_fit

K = 160
TOP = 1024


def _source(syntax, words):
    fmt = kaldi_syntax.HEADER
    magic, digest, n, k, bos, eos = fmt.unpack_from(syntax)
    if magic != kaldi_syntax.MAGIC or k != K or n < TOP:
        raise ValueError("Expected the original English class grammar")
    if hashlib.sha256(Path(words).read_bytes()).digest() != digest:
        raise ValueError("Wrong English grammar word IDs")
    raw = lzma.decompress(syntax[fmt.size :])
    group = np.frombuffer(raw, "u1", n)
    if len(raw) != 2 * n + k * k + k**3 or group.max() >= K or (group[bos], group[eos]) != (0, 1):
        raise ValueError("Invalid class table")
    s = np.frombuffer(raw, "i1", offset=n).astype("f4") / 8
    return digest, group, s[:n], s[n : n + k * k].reshape(k, k), s[n + k * k :].reshape(k, k, k)


def _counts(tokens, rank, group, block=1 << 22):
    """A zero token marks a sentence break. Unknown words retain their slot."""
    group = group.astype("i4")
    two = np.zeros(K * K, "i8")
    three = np.zeros(K**3, "i8")
    left = np.zeros(TOP * K, "i8")
    right = np.zeros(TOP * K, "i8")
    last = np.zeros(2, "i4")
    with Path(tokens).open("rb") as stream:
        while len(ids := np.fromfile(stream, "i4", block)):
            row = np.concatenate([last, ids])
            last = row[-2:].copy()
            a, b, c = row[:-2], row[1:-1], row[2:]
            valid = (b != 0) & (c != 0)
            ab = group[b] * K + group[c]
            two += np.bincount(ab[valid], minlength=len(two))
            tri = (group[a] * K * K + ab)[valid & (a != 0)]
            three += np.bincount(tri, minlength=len(three))
            for table, w, v in ((left, c, b), (right, b, c)):
                position = rank[w]
                hit = valid & (position < TOP)
                idx = position[hit] * K + group[v[hit]]
                table += np.bincount(idx, minlength=len(table))
    return two.reshape(K, K), three.reshape(K, K, K), left.reshape(TOP, K), right.reshape(TOP, K)


def _top(values, count):
    """Resolve ties at the sparse table boundary in class ID order."""
    flat = values.ravel()
    threshold = np.partition(flat, -count)[-count]
    stronger = np.flatnonzero(flat > threshold)
    tied = np.flatnonzero(flat == threshold)[: count - len(stronger)]
    return np.r_[stronger, tied]


def _sparse(cube):
    """One occupancy bit per class triple followed by the nonzero signed costs."""
    values = np.frombuffer(cube, "u1")
    return np.packbits(values != 0).tobytes() + values[values != 0].tobytes()


def from_counts(source, rank, counts, *, common=False, tuned=False):
    digest, group, un, bi, tri = source
    two, three, left, right = counts
    if len(rank) != len(group):
        raise ValueError("English word rank length mismatch")
    # Save deviations most likely to affect predictions on the training corpus.
    pair = (two + 0.1) / (two.sum(axis=1, keepdims=True) + K * 0.1)
    expected = three.sum(axis=-1, keepdims=True) * pair
    gain = (tri**2).astype("f8") * (expected + three)
    kept = _top(gain, 120_000)
    sparse = np.zeros_like(tri)
    sparse.ravel()[kept] = tri.ravel()[kept]

    def code(x, scale):
        return np.rint(x * scale).clip(-127, 127).astype("i1").tobytes()

    if tuned and not common:
        raise ValueError("Tuned English arcs need common-word fallback")
    flag = 15 if tuned else 7 if common else 3
    header = struct.pack("<4s32sIBBBB", b"TC03", digest, len(group), K, 2, 4, flag)
    raw = group.tobytes() + code(un, 4) + code(bi, 4) + _sparse(code(sparse, 2))
    grammar = header + lzma.compress(raw)
    ids = np.argsort(rank)[:TOP]
    raw = ids.astype("<u4").tobytes()
    for pairs, table in ((two.T, left), (two, right)):
        p = (pairs + 0.02) / (pairs.sum(axis=1, keepdims=True) + K * 0.02)
        prior = p[group[ids]]
        score = np.log((table + 2000 * prior) / (table.sum(axis=1, keepdims=True) + 2000) / prior)
        score[:, :2] = 0
        raw += code(score, 2)
    return grammar, hashlib.sha256(grammar).digest() + lzma.compress(raw)


def from_tokens(tokens, rank, syntax, words, *, common=False, tuned=False):
    source = _source(syntax, words)
    return from_counts(source, rank, _counts(tokens, rank, source[1]), common=common, tuned=tuned)


def _topic(grammar, rank, semantic):
    """Keep eight coarse directions for the 13,500 most frequent words."""
    if grammar[:4] not in (b"TC02", b"TC03") or semantic[:36] != b"LSA1" + grammar[4:36]:
        raise ValueError("Mismatched English grammar and association profiles")
    vectors = np.frombuffer(lzma.decompress(semantic[36:]), "i1").reshape(len(rank), 16)
    table = np.zeros((len(rank), 8), "i1")
    keep = rank < 13_500
    table[keep] = np.rint(vectors[keep, :8].astype("f8") / 18)
    # The signed int8 input rounds to [-7, 7], so each coefficient fits in four bits.
    packed = (table[:, ::2] & 15) | (table[:, 1::2] << 4)
    return b"TT01" + hashlib.sha256(grammar).digest() + lzma.compress(packed.tobytes(), preset=6)


def build(source, words, syntax, *, temp_dir=None, common=False, topic=False, tuned=False):
    """Return (grammar, neighbors), plus a third topic table if requested."""
    source, words = Path(source), Path(words)
    with source.open("rb") as stream:
        if (
            source.stat().st_size != kaldi_topic_fit.SOURCE_SIZE
            or hashlib.file_digest(stream, "md5").hexdigest() != kaldi_topic_fit.SOURCE_MD5
        ):
            raise ValueError("Unexpected training corpus")
    with TemporaryDirectory(dir=temp_dir) as temp:
        work = Path(temp)
        rank, context, pairs = kaldi_topic_fit._count(source, words, work)
        if topic:
            profiles = kaldi_topic_fit._profiles(context, pairs)
        del pairs
        grammar, neighbors = from_tokens(
            work / "tokens", rank, syntax, words, common=common, tuned=tuned
        )
    if not topic:
        return grammar, neighbors
    semantic = kaldi_topic_fit._encode(rank, kaldi_topic_fit._project(profiles), words)
    return grammar, neighbors, _topic(grammar, rank, semantic)
