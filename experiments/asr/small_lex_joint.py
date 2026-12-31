"""Store the shared English grammar's two dictionaries as one sorted word list.

Base IDs are alphabetical. Extra IDs group alphabetic runs by training
frequency. The class of each word recovers both original orders. Spelling
rules only add alignment slots: all phone symbols are still transmitted.
"""

import bz2
import hashlib
import lzma
import struct
from io import BytesIO
from itertools import pairwise

import numpy as np

from . import small_en_entropy as ans
from . import small_graph_storage, small_lex, small_lex_storage

GRAPH = "en_graph/graph.xz"
RARE = "en_graph/rare.xz"
MAGIC = b"LSX2"


def _front(keys):
    """After each word, move back to the next shared prefix and append its tail."""
    previous = b""
    out = bytearray()
    for key in keys:
        n = 0
        while n < min(len(previous), len(key)) and previous[n] == key[n]:
            n += 1
        if key <= previous or len(previous) - n >= 32 or min(key) < 32:
            raise ValueError("Unsupported lexical order or spelling")
        out.append(len(previous) - n)
        out.extend(key[n:])
        previous = key
    return bz2.compress(out)


def _words(data):
    raw = bz2.decompress(data)
    starts = np.flatnonzero(np.frombuffer(raw, "u1") < 32).tolist()
    if not starts or starts[0]:
        raise ValueError("Missing spelling prefix")
    previous = b""
    keys = []
    for start, end in zip(starts, starts[1:] + [len(raw)], strict=True):
        keep = len(previous) - raw[start]
        word = previous[:keep] + raw[start + 1 : end]
        if keep < 0 or word <= previous:
            raise ValueError("Invalid spelling prefix")
        keys.append(word)
        previous = word
    return keys


def _spelling(keys):
    # Give x and u room to emit two sounds. Unusual pronunciations that
    # still exceed the spelling length use the legacy side stream.
    return [word.replace(b"x", b"ks").replace(b"u", b"yu") for word in keys]


def _phones(head):
    n = int.from_bytes(head[42:46], "little")
    return small_graph_storage._labels(head[46 : 46 + n])["#0"]


def _strip(paths, first):
    return [p[:-1] if p and p[-1] >= first else p for p in paths.split(b"\0")]


def _tags(paths, first):
    # Kaldi orders this dictionary's labels B, E, I, S for each sound.
    # Place all phones in the interior, then repair the two endpoints.
    table = bytes((4 * i + 5) % 256 for i in range(256))
    tagged = []
    for path in paths:
        if not path or 0 in path or 4 * max(path) + 6 >= first:
            raise ValueError("Invalid compact phone")
        row = bytearray(path.translate(table))
        if len(row) == 1:
            row[0] += 1
        else:
            row[0] -= 2
            row[-1] -= 1
        tagged.append(bytes(row))
    return small_lex._homophones(tagged, first)[1]


def pack(shared, raw):
    """Pack a restored LEX1 side table and an HLG1EN with a shared base lexicon."""
    end = 42 + int.from_bytes(shared[38:42], "little")
    labels = shared[42:end]
    head = shared[:42] + shared[end:]
    if not shared.startswith(b"HLG1EN") or not raw.startswith(
        b"LEX1" + hashlib.sha256(labels).digest()
    ):
        raise ValueError("Mismatched base words")
    n, size = struct.unpack_from("<II", raw, 40)
    start = 48 + n
    base = [line.split()[0] for line in labels.splitlines()]
    names = raw[start : start + size].splitlines()
    if not 0 < n <= 131071 or len(names) != n:
        raise ValueError("Invalid English dictionary size")
    keys = sorted(base[1:-3] + names)
    graph = lzma.compress(head)
    graph = b"LSG1" + struct.pack("<I", len(graph)) + graph + _front(keys)
    runs = np.cumsum([1] + [a > b for a, b in pairwise(names)], dtype="i4")
    # Id zero is reserved for base words. Later runs are larger and merit
    # smaller codes. Stable sorting reverses this permutation at install time.
    ids = dict(zip(names, runs[-1] + 1 - runs, strict=True))
    groups = np.fromiter((ids.get(k, 0) for k in keys), "i4", count=len(keys))
    stream = BytesIO()
    stream.write(MAGIC + hashlib.sha256(shared + raw).digest() + raw[:48])
    ans._field(stream, np.zeros_like(groups), groups, 64, bits=2)
    first = _phones(head)
    paths = _strip(raw[start + size :], first)
    if len(paths) != len(keys) or not all(paths):
        raise ValueError("Mismatched English pronunciations")
    table = bytes(max(0, (i - 3) // 4) for i in range(256))
    plain = [p.translate(table) for p in paths]
    if _tags(plain, first) != raw[start + size :]:
        raise ValueError("Nonstandard positional labels")
    spell = _spelling(keys)
    data, extra = small_lex_storage._align(spell, plain)
    body = raw[48:start] + data[small_lex_storage._order(spell)].tobytes() + extra
    filters = [{"id": lzma.FILTER_LZMA2, "preset": 6 | lzma.PRESET_EXTREME, "lc": 1, "pb": 0}]
    stream.write(lzma.compress(body, filters=filters))
    return graph, stream.getvalue()


def unpack(graph, rare):
    """Return the original shared graph records and dictionary before installation."""
    if not graph.startswith(b"LSG1") or not rare.startswith(MAGIC):
        raise ValueError("Missing shared English dictionary")
    end = 8 + int.from_bytes(graph[4:8], "little")
    head = lzma.decompress(graph[8:end])
    keys = _words(graph[end:])
    source = BytesIO(rare[84:])
    groups = ans._field(source, np.zeros(len(keys), "i4"), None, 64, bits=2)
    order = np.argsort(-groups, kind="stable")
    n, size = struct.unpack_from("<II", rare, 76)
    if not n or np.count_nonzero(groups) != n:
        raise ValueError("Invalid English run count")
    words = b"\n".join(keys[i] for i in order[:n])
    base = [b"<eps>", *(keys[i] for i in order[n:]), b"#0", b"<s>", b"</s>"]
    labels = b"".join(word + b" " + str(i).encode() + b"\n" for i, word in enumerate(base))
    if len(words) != size or len(labels) != int.from_bytes(head[38:42], "little"):
        raise ValueError("Inconsistent reconstructed word IDs")
    shared = head[:42] + labels + head[42:]
    body = lzma.decompress(source.read())
    spell = _spelling(keys)
    first = _phones(head)
    paths = small_lex_storage._expand(spell, small_lex_storage._order(spell), body[n:], first)
    raw = rare[36:84] + body[:n] + words + _tags(_strip(paths, first), first)
    if hashlib.sha256(shared + raw).digest() != rare[4:36]:
        raise ValueError("Shared English dictionary checksum mismatch")
    return shared, raw


def original(graph, rare):
    shared, raw = unpack(graph, rare)
    lexicon = lzma.compress(raw)
    return lzma.compress(small_graph_storage._convert(shared, lexicon, True)), lexicon


def store(assets):
    """Use the shared layout only after a byte-for-byte round trip."""
    paths = [assets / key for key in (GRAPH, RARE, "en_lm/english.lm")]
    if any(p.parent.is_symlink() or p.is_symlink() or not p.is_file() for p in paths):
        return {}
    with paths[2].open("rb") as f:
        if f.read(4) != b"EN4J":
            return {}
    inputs = tuple(p.read_bytes() for p in paths[:2])
    if not all(x.startswith(b"\xfd7zXZ\0") for x in inputs):
        return {}
    raw = lzma.decompress(inputs[0])
    if raw[-36:-32] != b"EGL1":
        return {}
    shared = small_graph_storage._convert(raw, inputs[1], False)
    try:
        pair = pack(shared, lzma.decompress(inputs[1]))
        if sum(map(len, pair)) < sum(map(len, inputs)) and original(*pair) == inputs:
            return dict(zip((GRAPH, RARE), pair, strict=True))
    except ValueError:
        pass
    return {}


def restore(assets):
    paths = [assets / key for key in (GRAPH, RARE)]
    before = original(*(p.read_bytes() for p in paths))
    for p, data in zip(paths, before, strict=True):
        p.write_bytes(data)
