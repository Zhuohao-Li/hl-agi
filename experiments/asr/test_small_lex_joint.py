"""A synthetic two-part pronunciation table without acoustic or text assets."""

import bz2
import hashlib
import struct
from zipfile import ZipFile

import pytest

from experiments.asr import small_bundle
from experiments.asr import small_lex_joint as codec


def _records():
    # The base IDs are lexical. The additional IDs have many short, out-of-
    # order runs, including a group that needs more than eight bits to index.
    base = [b"<eps>", b"<unk>", b"a", b"cat", b"cut", b"xu", b"#0", b"<s>", b"</s>"]
    names = [b"zulu", b"xylophone", b"act", b"acted"] + [
        f"v{i:03}".encode() for i in reversed(range(300))
    ]
    labels = b"".join(w + b" " + str(i).encode() + b"\n" for i, w in enumerate(base))
    pieces = (labels, b"<eps> 0\n#0 167\n", b"1", b"2", b"1", b"lex", b"EGL1" + bytes(32))
    shared = b"HLG1EN" + bytes(32) + b"".join(struct.pack("<I", len(p)) + p for p in pieces)
    # One singleton, a homophone pair, and an exception longer than its spelling.
    paths = [bytes([1]), bytes([4, 5, 6, 7]), bytes([7, 8]), bytes([7, 8])]
    keys = sorted(base[1:-3] + names)
    paths.extend(bytes([2, 1 + i // 20, 1 + i % 20]) for i in range(len(keys) - len(paths)))
    words = b"\n".join(names)
    raw = (
        b"LEX1"
        + hashlib.sha256(labels).digest()
        + struct.pack("<III", 3, len(names), len(words))
        + bytes([53]) * len(names)
        + words
        + codec._tags(paths, 167)
    )
    return shared, raw


def test_exact_labels_frequencies_and_position_tags():
    expected = _records()
    graph, rare = codec.pack(*expected)
    assert codec.unpack(graph, rare) == expected
    with pytest.raises(ValueError, match="checksum"):
        codec.unpack(graph, rare[:4] + bytes(32) + rare[36:])
    with pytest.raises(ValueError, match="Missing"):
        codec.unpack(graph, b"LSX1")
    with pytest.raises(ValueError, match="base words"):
        codec.pack(expected[0], b"LEX1" + bytes(80))


def test_reversible_suffixes():
    words = [b"<unk>", b"b", b"b's", b"car", b"carp", b"cat", b"dog"]
    assert codec._words(codec._front(words)) == words
    for bad in ([b"z", b"a"], [b"x", b"x"], [b"a\1"], [b"a" * 32, b"b"]):
        with pytest.raises(ValueError):
            codec._front(bad)
    with pytest.raises(ValueError):
        codec._words(bz2.compress(b"\x01tail"))


def test_module_only_in_joined_zip(tmp_path, monkeypatch):
    assets = tmp_path / "assets"
    assert codec.store(assets) == {}
    graph, rare = codec.pack(*_records())
    for name, body in (
        (codec.GRAPH, b"header"),
        (codec.RARE, b"side"),
        ("en_lm/english.lm", b"EN4J"),
    ):
        p = assets / name
        p.parent.mkdir(exist_ok=True, parents=True)
        p.write_bytes(body)
    assert codec.store(assets) == {}
    assert "small_lex_joint" not in small_bundle._runtime_modules(assets)
    monkeypatch.setattr(codec, "store", lambda root: {codec.GRAPH: graph, codec.RARE: rare})
    app = tmp_path / "app.pyz"
    small_bundle._write(app, assets)
    with ZipFile(app) as z:
        assert z.read(codec.GRAPH) == graph
        assert z.read(codec.RARE) == rare
        assert "experiments/asr/small_lex_joint.py" in z.namelist()
        assert "experiments/asr/small_en_entropy.py" in z.namelist()
