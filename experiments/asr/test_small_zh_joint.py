"""Losslessly recover the compact Mandarin speech graph and sparse 4-gram."""

import hashlib
import lzma
import struct
from collections import Counter
from io import BytesIO
from zipfile import ZipFile

import numpy as np
import pytest

from experiments.asr import (
    small_bundle,
    small_graph_storage,
    small_zh,
    small_zh_joint,
    small_zh_prior,
)


def _seeds():
    labels = ["<eps>", "<unk>", "一", "二", "三", "四", "#0", "<s>", "</s>"]
    words = {word: i for i, word in enumerate(labels)}
    text = "".join(f"{word} {i}\n" for word, i in words.items()).encode()
    # A self-loop, a cycle and three counts using the escape representation.
    rows = {
        "一二三四": 24000,
        "一二一四": 1,
        "三二": 255,
        "三二三四": 256,
        "一一一一": 1500,
        "四": 1,
    }
    triples = Counter()
    for line, n in rows.items():
        ids = [words["<s>"], *[words[w] for w in line], words["</s>"]]
        for i in range(len(line)):
            a, b, c = ids[i : i + 3]
            triples[b, c, a] += n
    raw = np.array([(*k, v) for k, v in sorted(triples.items())], "<u2").T.tobytes()
    pieces = (text, b"phones", b"1", b"4", b"1", b"lexicon", raw)
    graph = lzma.compress(
        b"HLG1ZH" + bytes(32) + b"".join(struct.pack("<I", len(p)) + p for p in pieces)
    )
    # Additional text contributes n-grams absent from the speech graph.
    full = small_zh.lm._counts([*rows, "一四四四", "二二三四"], words)
    tables = [(keys, np.zeros(len(keys), "i8")) for keys, _ in full]
    lm = small_zh.MAGIC + hashlib.sha256(text).digest() + small_zh._encode(tables, words)
    prior = small_zh_prior.encode(lm, [np.geomspace(1e-20, 0.9, len(k)) for k, c in tables])
    return graph, lm, prior


def _write(root, files):
    for name, content in zip(small_zh_joint.NAMES, files, strict=True):
        path = root / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(content)


def test_exact_joint_streams_and_atomic_validation(tmp_path):
    orig = _seeds()
    packed = small_zh_joint.pack(*orig)
    assert small_zh_joint.unpack(*packed) == orig
    g, lm, p = packed
    bad = (g[:4] + bytes(32) + g[36:], lm, p)
    _write(tmp_path, bad)
    with pytest.raises(ValueError, match="checksum"):
        small_graph_storage.restore_graphs(tmp_path)
    assert tuple((tmp_path / f).read_bytes() for f in small_zh_joint.NAMES) == bad
    _write(tmp_path, packed)
    small_graph_storage.restore_graphs(tmp_path)
    small_graph_storage.restore_graphs(tmp_path)
    assert tuple((tmp_path / f).read_bytes() for f in small_zh_joint.NAMES) == orig
    with pytest.raises(ValueError, match="Truncated"):
        small_zh_joint.unpack(g, lm, p[:-2])
    with pytest.raises(ValueError, match="Trailing"):
        small_zh_joint.unpack(g, lm + b"x", p)
    with pytest.raises(ValueError, match="prior"):
        small_zh_joint.pack(*orig[:2], b"ZWP1" + bytes(50))


def test_wide_integer_buckets_and_remainders():
    stream = BytesIO()
    x = np.array([0, 1, 7, 8, 15, 16, 31, 32, 255, 256, 257, 4095, 4096, 65535], "i4")
    context = x % 3
    small_zh_joint._codes(stream, context, x, wide=True)
    stream.seek(0)
    assert np.array_equal(small_zh_joint._codes(stream, context, wide=True), x)
    assert stream.read() == b""


def test_omit_balances_negative_scores_without_using_self_loops_or_boundaries():
    # Two overlapping paths with open endpoints and an internal self-loop.
    left = np.array([0, 1, 1, 2, 2, 3])
    right = np.array([1, 1, 2, 1, 3, 4])
    expected = np.array([6, 300, 9, 3, 6, 6])
    priority = np.bincount(left, minlength=5) + np.bincount(right, minlength=5)
    keep, forest = small_zh_joint._omit(
        left, right, priority, np.array([1, 0, 0, 0, 1], bool), -np.arange(1, len(left) + 1)
    )
    assert keep[1] and (~keep).sum() == 3
    result = np.where(keep, expected, 0)
    small_zh_joint._balance(result, len(priority), forest)
    assert np.array_equal(result, expected)


def test_optional_bundle_keeps_rans_for_plain_english(tmp_path, monkeypatch):
    root = tmp_path / "assets"
    assert small_zh_joint.store(root) == {}
    originals = _seeds()
    _write(root, originals)
    assert small_zh_joint.store(root) == {}  # Tiny artificial counts would grow.
    (root / "en_lm").mkdir()
    (root / "en_lm/english.lm").write_bytes(b"EN4B")
    assert "small_en_entropy" not in small_bundle._runtime_modules(root)
    assert "small_zh_joint" not in small_bundle._runtime_modules(root)
    packed = dict(zip(small_zh_joint.NAMES, small_zh_joint.pack(*originals), strict=True))
    monkeypatch.setattr(small_zh_joint, "store", lambda root: packed)
    app = tmp_path / "app.pyz"
    small_bundle._write(app, root)
    with ZipFile(app) as z:
        assert "experiments/asr/small_zh_joint.py" in z.namelist()
        assert "experiments/asr/small_en_entropy.py" in z.namelist()
        assert all(z.read(name) == value for name, value in packed.items())
