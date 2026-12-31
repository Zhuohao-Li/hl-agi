"""Use siblings already present in the bundle to reproduce graph inputs."""

import hashlib
import lzma
import struct
from io import BytesIO

import numpy as np

from . import small_graph, small_graph_en, small_lex, small_lex_storage, small_zh

_MAGIC = b"GSH1"
_RANKED = b"GSH2"
_PRIOR = "zh_lm/prior.xz"
_RARE = "en_graph/rare.xz"
_GRAPH = {"en_graph/graph.xz": "en_graph/rare.xz", "zh_graph/graph.xz": "zh_lm/suffix.kn"}


def _labels(data):
    return {word: int(i) for word, i in (line.split() for line in data.decode().splitlines())}


def _lexicon(words, phones, rare):
    # The expanded dictionary contains every original phone sequence. Remove
    # extension-specific homophone tags, then number base homophones afresh.
    first = phones["#0"]
    _, count, size = struct.unpack_from("<III", rare, 36)
    start = 48 + count
    additions = set(rare[start : start + size].decode().splitlines())
    keys = sorted((words.keys() | additions) - {"<eps>", "<s>", "</s>", "#0"})
    paths = rare[start + size :].split(b"\0")
    seqs = [p[:-1] if p[-1] >= first else p for w, p in zip(keys, paths, strict=True) if w in words]
    return small_lex._lexicon(small_lex._homophones(seqs, first)[1], words, phones)


def _trigrams(words, lm, data, inverse, prior=None):
    # Every training trigram also occurs in the four-gram corpus. Only the
    # subset bitmap and its within-corpus frequencies need to be transmitted.
    base = len(words)
    tables = small_zh._decode(lm[36:], words)
    keys, freq = tables[2]
    if prior is None or not len(keys):
        order = np.argsort(freq, kind="stable")
    else:
        # Sparse four-gram seeds omit most counts. Given a similar number of
        # continuations, larger stored probability masses predict larger counts.
        from . import small_zh_prior

        if not prior.startswith(small_zh_prior.MAGIC + small_zh_prior._digest(lm)):
            raise ValueError("Wrong prior for shared graph")
        start = len(tables[0][0]) + len(tables[1][0])
        scores = np.frombuffer(lzma.decompress(prior[37:]), "u1", len(keys), start)
        history = keys // base
        offsets = np.r_[0, np.flatnonzero(history[1:] != history[:-1]) + 1, len(keys)]
        widths = np.diff(offsets)
        bins = np.repeat(np.floor(np.log2(widths)).astype("u1"), widths)
        order = np.lexsort((scores, bins))
    if not inverse:
        b, c, a, n = np.frombuffer(data, "<u2").reshape(4, -1).astype("u8")
        src = (a * base + b) * base + c
        index = np.searchsorted(keys, src)
        if np.any(index >= len(keys)) or not np.array_equal(keys[index], src):
            return data
        all_counts = np.zeros(len(keys), "<u2")
        all_counts[index] = n
        ranked = all_counts[order]
        values = ranked[ranked > 0]
        return (
            np.packbits(ranked > 0).tobytes()
            + values.clip(max=255).astype("u1").tobytes()
            + values[values >= 255].astype("<u2").tobytes()
        )
    size = (len(keys) + 7) // 8
    mask = np.unpackbits(np.frombuffer(data, "u1", size), count=len(keys)).astype(bool)
    n = np.frombuffer(data, "u1", int(mask.sum()), size).astype("<u2")
    n[n == 255] = np.frombuffer(data, "<u2", offset=size + len(n))
    a, rem = np.divmod(keys[order[mask]], base * base)
    b, c = np.divmod(rem, base)
    original = np.argsort((b * base + c) * base + a)
    return np.array([b, c, a, n], "<u2")[:, original].tobytes()


def _convert(raw, side, inverse, prior=None, english=None):
    stream, out = BytesIO(raw), BytesIO()
    header = stream.read(38)
    if len(header) != 38 or header[:6] not in (b"HLG1EN", b"HLG1ZH"):
        raise ValueError("Unknown graph storage format")
    out.write(header)
    en = header[:6] == b"HLG1EN"
    for name in small_graph._FILES:
        (n,) = struct.unpack("<I", stream.read(4))
        piece = stream.read(n)
        if not n or len(piece) != n:
            raise ValueError(f"Invalid graph record for {name}")
        if name == "words.txt":
            words = _labels(piece)
            digest = hashlib.sha256(piece).digest()
        if name == "phones.txt":
            phones = _labels(piece)
        if name == "L_disambig.fst" and en:
            rare = lzma.decompress(side)
            if rare[:36] != b"LEX1" + digest:
                raise ValueError("Wrong extended lexicon")
            # Native OpenFst property flags must be kept verbatim.
            size = small_graph_en._HEADER
            piece = piece[:size] + (_lexicon(words, phones, rare)[size:] if inverse else b"")
        if (
            name == "G.fst"
            and en
            and english is not None
            and piece.startswith(b"EGP1" if inverse else b"EGQ1")
        ):
            from . import small_graph_predict

            piece = small_graph_predict.transform(piece, english, inverse)
        if name == "G.fst" and not en:
            if side[:36] != small_zh.MAGIC + digest:
                raise ValueError("Wrong Mandarin vocabulary")
            piece = _trigrams(words, side, piece, inverse, prior)
            if not inverse and len(piece) >= n:
                return raw
        out.write(struct.pack("<I", len(piece)))
        out.write(piece)
    if stream.read():
        raise ValueError("Trailing graph bytes")
    return out.getvalue()


def _pronunciations(data, assets, inverse):
    # The first two records are identical in ordinary and shared HLG1 seeds.
    # Only read their prefix. L_disambig itself needs the restored dictionary.
    graph = assets / "en_graph/graph.xz"
    if not inverse and (not graph.is_file() or graph.is_symlink()):
        return data
    with graph.open("rb") as f:
        if f.read(4) != _MAGIC:
            f.seek(0)
        with lzma.open(f) as stream:
            if stream.read(38)[:6] != b"HLG1EN":
                raise ValueError("Missing English word IDs")
            labels, phones = (
                stream.read(int.from_bytes(stream.read(4), "little")) for _ in range(2)
            )
    magic = small_lex_storage.MAGIC
    raw = lzma.decompress(data[len(magic) :] if inverse else data)
    if not inverse and not raw.startswith(b"LEX1"):
        return data
    body = small_lex_storage.transform(raw, labels, _labels(phones)["#0"], inverse)
    packed = lzma.compress(body)
    if inverse:
        return packed
    result = magic + packed
    if len(result) < len(data) and _pronunciations(result, assets, True) == data:
        return result
    return data


def store(name, data, assets):
    if not data.startswith(b"\xfd7zXZ\0"):
        return data
    if name == _RARE:
        return _pronunciations(data, assets, False)
    if name not in _GRAPH:
        return data
    side = assets / _GRAPH[name]
    if not side.is_file() or side.is_symlink():
        return data
    original = lzma.decompress(data)
    prior = None
    p = assets / _PRIOR
    if name == "zh_graph/graph.xz" and p.is_file() and not p.is_symlink():
        prior = p.read_bytes()
    shared = _convert(original, side.read_bytes(), False, prior, assets / "en_lm/english.lm")
    if shared is original:
        return data
    header = _RANKED + hashlib.sha256(prior).digest() if prior is not None else _MAGIC
    result = header + lzma.compress(shared)
    if len(result) >= len(data) or restore(name, result, assets) != data:
        return data
    return result


def restore(name, data, assets):
    if name == _RARE and data.startswith(small_lex_storage.MAGIC):
        return _pronunciations(data, assets, True)
    if name not in _GRAPH or not data.startswith((_MAGIC, _RANKED)):
        return data
    prior = None
    if data.startswith(_RANKED):
        prior = (assets / _PRIOR).read_bytes()
        if data[4:36] != hashlib.sha256(prior).digest():
            raise ValueError("Mismatched shared graph prior")
    shared = lzma.decompress(data[36 if prior is not None else 4 :])
    side = (assets / _GRAPH[name]).read_bytes()
    return lzma.compress(_convert(shared, side, True, prior, assets / "en_lm/english.lm"))


def restore_graphs(assets):
    """Read shared records only after the language tables have been extracted."""
    for name in (_RARE, *_GRAPH):
        path = assets / name
        if path.is_file():
            data = path.read_bytes()
            if name == _RARE and data.startswith(b"LSX2"):
                from . import small_lex_joint

                small_lex_joint.restore(assets)
                continue
            if name == "zh_graph/graph.xz" and data.startswith(b"GSH3"):
                from . import small_zh_joint

                small_zh_joint.restore(assets)
                continue
            if name == "zh_graph/graph.xz" and data.startswith(b"GSH4"):
                from . import small_zh_full

                small_zh_full.restore(assets)
                continue
            original = restore(name, data, assets)
            if original is not data:
                path.write_bytes(original)
    # Class symbols reference both the recovered words and the rare-word prices.
    grammar = assets / "en_graph/tri.bin"
    if grammar.is_file() and grammar.read_bytes().startswith(b"TCS1"):
        from . import small_symbol

        small_symbol.restore(assets)
