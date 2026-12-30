"""Tiny suffix-inheritance tests, independent of the local news or Kaldi install."""

import io
import json
import zlib
from pathlib import Path

import numpy as np
import pytest

from experiments.asr import small_zh as small

SYMBOLS = ["<eps>", "<unk>", "甲", "乙", "丙", "丁", "#0", "<s>", "</s>"]
VOCAB = {w: i for i, w in enumerate(SYMBOLS)}
ROWS = ["甲乙丙丁", "甲乙甲丁", "丙乙", "丙乙丙丁", "戊丙", "丁"]


def _arpa(tables):
    stream = io.StringIO()
    small.lm._write(stream, tables, VOCAB)
    return stream.getvalue()


def test_exact_counts_and_backoff_after_suffix_inheritance():
    original = small.lm._counts(ROWS + ["甲乙丙丁"] * 260, VOCAB)
    encoded = small._encode(original, VOCAB)
    restored = small._decode(encoded, VOCAB)
    for (keys, counts), (got, values) in zip(original, restored, strict=True):
        np.testing.assert_array_equal(got, keys)
        np.testing.assert_array_equal(values, counts)
    assert _arpa(original) == _arpa(restored)
    with pytest.raises(ValueError, match="Truncated"):
        small._decode(zlib.compress(zlib.decompress(encoded)[:-1]), VOCAB)


def test_rank_gaps_above_one_byte():
    words = [chr(0x5000 + i) for i in range(300)]
    vocab = {word: i for i, word in enumerate([*SYMBOLS, *words])}
    tables = small.lm._counts([f"甲{w}乙" for w in words] + [f"丙{words[-1]}"], vocab)
    restored = small._decode(small._encode(tables, vocab), vocab)
    for a, b in zip(tables, restored, strict=True):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("stride", [0, 1, 48])
def test_pack_budget_vocabulary_and_standalone_restore(tmp_path, monkeypatch, stride):
    root = tmp_path / "kaldi/context/zh"
    for name in (small.lm.WORDS, small.lm.OLD + "/words.txt"):
        path = root / name
        path.parent.mkdir(parents=True)
        path.write_text("".join(f"{w} {i}\n" for w, i in VOCAB.items()))
    (root / small.lm.OLD / "G.fst").write_bytes(b"dense")
    monkeypatch.setattr(small.kaldi_news, "SOURCES", {})
    monkeypatch.setattr(small.kaldi_news, "_corpus", lambda _, **kw: ROWS)
    out = tmp_path / "packed"
    with pytest.raises(ValueError, match="needs"):
        small.pack(root, out, budget=1)
    assert not out.exists()
    size = small.pack(root, out, news_stride=stride)
    assert size == sum(p.stat().st_size for p in out.iterdir())
    assert (out / small.STRIDE).exists() == (stride != 1)
    monkeypatch.setattr(small.kaldi_news, "_corpus", lambda _: pytest.fail("read training corpus"))

    def run(args, check):
        assert check
        if args[0].name == "arpa-to-const-arpa":
            assert args[-2].read_text() == _arpa(small.lm._counts(ROWS, VOCAB))
            args[-1].write_bytes(b"model")
        else:
            assert args[0].name == "fstproject"
            args[-1].write_bytes(b"projected")

    monkeypatch.setattr(small.subprocess, "run", run)
    cache = small.unpack(out, root, Path("bin"))
    assert cache == tmp_path / "asr/kaldi_charlm"
    assert small.lm._checked(root, cache).read_bytes() == b"model"
    meta = json.loads((cache / "manifest.json").read_bytes())
    assert meta["config"].get("news_stride", 1) == stride
    if stride == 1:
        assert small.lm.build(root, cache).read_bytes() == b"model"
    else:
        with pytest.raises(ValueError, match="Mismatched"):
            small.lm.build(root, cache)
    assert {p.name for p in cache.iterdir()} == {"G.carpa", "old.fst", "manifest.json"}
    with pytest.raises(FileExistsError):
        small.unpack(out, root, Path("bin"))
    for name in (small.lm.WORDS, small.lm.OLD + "/words.txt"):
        path = root / name
        path.write_text(path.read_text().replace("甲", "戊"))
    with pytest.raises(ValueError, match="vocabulary"):
        small.unpack(out, root, Path("bin"))
