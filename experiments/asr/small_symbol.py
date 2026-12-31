"""Reversible storage for TC03 class, neighbor and topic symbols."""

import bz2
import hashlib
import lzma
import struct
import zlib
from io import BytesIO

import numpy as np

from . import small_en, small_en_entropy

_FILES = ("en_graph/tri.bin", "en_graph/special.bin", "en_graph/topic.bin")
_MAGIC = b"TCS1"
_HEADER = struct.Struct("<4s32sIBBBB")


def _contexts(assets, header):
    """Use only the restored word list and two unigram costs already in the bundle."""
    magic, digest, n, k, q, bw, flag = _HEADER.unpack(header)
    if (magic, k, q, bw) != (b"TC03", 160, 2, 4) or flag not in (3, 7, 15):
        raise ValueError("Wrong compact English grammar")
    folder = assets / "en_graph"
    with lzma.open(folder / "graph.xz") as stream:
        if stream.read(38)[:6] != b"HLG1EN":
            raise ValueError("Expected English graph")
        labels = stream.read(int.from_bytes(stream.read(4), "little"))
    with lzma.open(folder / "rare.xz") as stream:
        if stream.read(36) != b"LEX1" + hashlib.sha256(labels).digest():
            raise ValueError("Mismatched English lexicon")
        _, count, size = struct.unpack("<III", stream.read(12))
        costs = np.frombuffer(stream.read(count), "u1")
        extra = stream.read(size).splitlines()
    words = [row.split()[0] for row in labels.splitlines()]
    offset = len(words)
    words.extend(extra)
    text = b"".join(w + b" " + str(i).encode() + b"\n" for i, w in enumerate(words))
    if count != len(extra) or n != len(words) or hashlib.sha256(text).digest() != digest:
        raise ValueError("Mismatched English word IDs")

    with (assets / "en_lm/english.lm").open("rb") as stream:
        if stream.read(4) not in (b"EN4D", b"EN4J"):
            raise ValueError("Expected packed English LM")
        if stream.read(32) != hashlib.sha256(labels).digest():
            raise ValueError("Mismatched English LM vocabulary")
        stream.seek(36 + small_en._INFO.size + 4)
        ids, score = small_en._decode(stream, 0, bz2.decompress)[:2]
    price = np.full(n, 64, "i4")
    if ids.max() >= offset:
        raise ValueError("Invalid English LM vocabulary")
    price[ids] = -4 * score
    price[offset:] = costs // 2
    endings = b"ings ness ing ly ed 's s er ful tion al ous ive able ble en est".split()
    suffix = np.array(
        [next((i for i, e in enumerate(endings, 1) if w.endswith(e)), 0) for w in words], "i4"
    )
    return (price - 28).clip(0, 35), suffix


def _transform(contexts, parts, inverse):
    """Share the context computation between packing and unpacking."""
    price, suffix = contexts
    n, k = len(price), 160
    raw = [None] * 3 if inverse else list(parts)
    streams = [BytesIO(x) for x in parts] if inverse else [BytesIO() for _ in parts]

    def field(index, ctx, at=0, values=None, lanes=64):
        ctx = ctx.ravel()
        if not inverse and values is None:
            values = np.frombuffer(raw[index], "u1", len(ctx), at)
        x = small_en_entropy._field(streams[index], ctx, None if inverse else values, lanes)
        return x.astype("u1")

    uni = field(0, price, n).view("i1")
    cost = -uni.astype("i4")
    group = field(0, 3 * suffix + ((cost - 40) // 10).clip(0, 2))
    if group.max() >= k or cost.min() < 0 or cost.max() > 64:
        raise ValueError("Invalid English class or prior")
    # Model a sparse triple by its history's fanout and the two-class successor cost.
    start = 2 * n + k * k
    if inverse:
        pairs = streams[0].read(int.from_bytes(streams[0].read(4), "little"))
        pairs = lzma.decompress(pairs)
    else:
        bits = np.unpackbits(np.frombuffer(raw[0], "u1", k**3 // 8, start))
        pairs = raw[0][2 * n : start] + bits.reshape(-1, k).sum(axis=1).astype("u1").tobytes()
        pairs += raw[1][:4096]
        compressed = lzma.compress(pairs)
        streams[0].write(len(compressed).to_bytes(4, "little") + compressed)
    pair = np.frombuffer(pairs, "i1", k * k).reshape(k, k)
    count = np.frombuffer(pairs, "u1", k * k, k * k).reshape(k, k)
    mass = np.bincount(group, weights=1 << ((64 - cost) // 3), minlength=k)
    bins = np.array([3 * (int(m + 1).bit_length() - 1) - 64 for m in mass], "i4")
    degree = np.log2(count.astype("i4") + 1).astype("i4")
    context = degree[:, :, None] * 16 + ((bins + pair + 48) // 4).clip(0, 15)
    mask = field(0, context, values=None if inverse else bits, lanes=512)
    if mask.max() > 1 or not np.array_equal(mask.reshape(k, k, k).sum(2), count):
        raise ValueError("Invalid English class fanout")
    values = field(0, context.ravel()[mask.astype(bool)], start + k**3 // 8)
    data = (
        group.tobytes()
        + uni.tobytes()
        + pair.tobytes()
        + np.packbits(mask).tobytes()
        + values.tobytes()
    )

    # Keep the complete 32-bit ID list, including words outside the initial lexicon.
    ids = np.frombuffer(pairs, "<u4", offset=2 * k * k)
    if len(ids) != 1024 or ids.max() >= n or not ids.min() or len(np.unique(ids)) != len(ids):
        raise ValueError("Invalid English neighbor IDs")
    cls = group[ids]
    bucket = cost[ids] // 4 + 16 * (np.bincount(group)[cls] == 1)
    local = np.stack((pair.T[cls], pair[cls])) + bins
    neighbors = field(1, 4 * bucket[None, :, None] + ((local + 40) // 8).clip(0, 3), 4096)

    # Retain all signed nibbles exactly, splitting off the many empty rows.
    if not inverse:
        packed = np.frombuffer(raw[2], "u1").reshape(n, 4)
    used = field(2, cost // 2, values=None if inverse else packed.any(axis=1).astype("u1"))
    if used.max() > 1:
        raise ValueError("Invalid English topic mask")
    active = used.astype(bool)
    digits = None
    if not inverse:
        x = packed[active]
        digits = np.stack((x & 15, x >> 4), axis=-1).ravel()
    y = field(2, np.tile(np.arange(8), active.sum()), values=digits)
    if not inverse:
        return tuple(f.getvalue() for f in streams)
    if any(f.read(1) for f in streams) or y.max(initial=0) > 15:
        raise ValueError("Trailing or corrupt English symbols")
    packed = np.zeros((n, 4), "u1")
    packed[active] = (y[::2] | (y[1::2] << 4)).reshape(-1, 4)
    return data, ids.tobytes() + neighbors.tobytes(), packed.tobytes()


def _read(assets, encoded):
    first, side, topic = encoded
    if not first.startswith(_MAGIC):
        raise ValueError("Not a compact English symbol stream")
    header = first[36 : 36 + _HEADER.size]
    parts = (first[36 + _HEADER.size :], side, topic)
    raw = _transform(_contexts(assets, header), parts, True)
    if hashlib.sha256(header + b"".join(raw)).digest() != first[4:36]:
        raise ValueError("Mismatched English symbols")
    # LZMA can yield different bytes across systems. Bind both dependent files
    # to the verified local representation, just as the original builder does.
    grammar = header + lzma.compress(raw[0])
    digest = hashlib.sha256(grammar).digest()
    return grammar, digest + lzma.compress(raw[1]), b"TT01" + digest + lzma.compress(raw[2])


def store(assets):
    paths = [assets / f for f in _FILES]
    lm = assets / "en_lm/english.lm"
    deps = [assets / "en_graph/graph.xz", assets / "en_graph/rare.xz", lm]
    if any(p.parent.is_symlink() or p.is_symlink() or not p.is_file() for p in paths + deps):
        return {}
    with lm.open("rb") as stream:
        if stream.read(4) not in (b"EN4D", b"EN4J"):
            return {}
    old = tuple(p.read_bytes() for p in paths)
    grammar, side, topic = old
    if not grammar.startswith(b"TC03"):
        return {}
    digest = hashlib.sha256(grammar).digest()
    if side[:32] != digest or topic[:36] != b"TT01" + digest:
        raise ValueError("Mismatched English class bindings")
    header = grammar[: _HEADER.size]
    raw = tuple(lzma.decompress(x) for x in (grammar[_HEADER.size :], side[32:], topic[36:]))
    if len(raw[1]) != 1024 * 324 or len(raw[2]) != 4 * _HEADER.unpack(header)[2]:
        return {}
    converted = _transform(_contexts(assets, header), raw, False)
    fingerprint = hashlib.sha256(header + b"".join(raw)).digest()
    encoded = (_MAGIC + fingerprint + header + converted[0], *converted[1:])
    if sum(map(len, encoded)) >= sum(map(len, old)) or _read(assets, encoded) != old:
        return {}
    return dict(zip(_FILES, encoded, strict=True))


def restore(assets):
    """Check all three streams before writing any restored assets."""
    paths = [assets / f for f in _FILES]
    try:
        result = _read(assets, tuple(p.read_bytes() for p in paths))
    except (struct.error, IndexError, lzma.LZMAError, zlib.error) as error:
        raise ValueError("Corrupt compressed English symbols") from error
    for path, data in zip(paths, result, strict=True):
        path.write_bytes(data)
