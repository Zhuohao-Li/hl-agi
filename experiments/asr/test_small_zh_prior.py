import zlib

import numpy as np
import pytest

from experiments.asr import kaldi_charlm as lm
from experiments.asr import small_storage, small_zh
from experiments.asr import small_zh_prior as prior
from experiments.asr import small_zh_prior_fit as fit

WORDS = ["<eps>", "<unk>", "甲", "乙", "丙", "丁", "#0", "<s>", "</s>"]
VOCAB = {w: i for i, w in enumerate(WORDS)}
ROWS = ["甲乙丙丁", "乙乙甲丁", "甲", "乙丙丁", "丙甲", "丁乙甲乙丙", "戊", "甲丁丁"]
NEWS = ["甲乙丙甲", "戊甲乙", "乙乙甲丁", "丙乙"] * 130


def sample():
    speech = lm._counts(ROWS, VOCAB)
    full = lm._counts(ROWS + NEWS, VOCAB)
    tables, probs = fit.select(fit.estimate(full, VOCAB), speech, VOCAB, (2, 14, 35))
    assert np.isin(speech[2][0], tables[2][0]).all()
    seed = small_zh.MAGIC + bytes(32) + small_zh._encode(tables, VOCAB)
    return seed, prior.encode(seed, probs)


def test_rank_and_mass_roundtrip():
    raw, side = sample()
    payload = small_storage.store("zh_lm/suffix.kn", raw)
    restored = small_storage.restore("zh_lm/suffix.kn", payload)
    assert restored == raw
    tables = small_zh._decode(restored[36:], VOCAB)
    assert not tables[-1][1].any()
    second = restored[:36] + zlib.compress(zlib.decompress(restored[36:]), 1)
    levels = list(prior.levels(tables, VOCAB, second, side))
    assert len(levels) == 4
    assert np.isclose(levels[0][1].sum(), 1)
    for n, (keys, p, b) in enumerate(levels):
        assert np.isfinite(p).all() and np.all((p >= 0) & (p <= 1))
        if b is None:
            continue
        children, q, _ = levels[n + 1]
        for key, u in zip(keys, b, strict=True):
            keep = children // len(VOCAB) == key
            lower = p[keys.searchsorted(children[keep] % len(VOCAB) ** (n + 1))]
            assert np.isclose(q[keep].sum() + u * (1 - lower.sum()), 1)


def test_incompatible_prior():
    raw, side = sample()
    tables = small_zh._decode(raw[36:], VOCAB)
    for bad in (
        b"",
        b"XXXX" + side[4:],
        side[:4] + bytes(32) + side[36:],
        side[:36] + b"\0" + side[37:],
    ):
        with pytest.raises(ValueError):
            list(prior.levels(tables, VOCAB, raw, bad))
    with pytest.raises(ValueError):
        fit.select(
            fit.estimate(lm._counts(ROWS, VOCAB), VOCAB),
            lm._counts(ROWS, VOCAB),
            VOCAB,
            (1, 1, 1e10),
        )


def test_training_only_pack(tmp_path, monkeypatch):
    for name in (lm.WORDS, lm.OLD + "/words.txt"):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(f"{w} {i}\n" for i, w in enumerate(WORDS)))
    monkeypatch.setattr(fit.kaldi_news, "SOURCES", {})
    monkeypatch.setattr(
        fit.kaldi_news,
        "_corpus",
        lambda _, news_stride=1: iter(ROWS + NEWS if news_stride else ROWS),
    )
    out = tmp_path / "zh_lm"
    size = fit.pack(tmp_path, out)
    data = (out / small_zh.NAME).read_bytes()
    side = (out / small_zh.PRIOR).read_bytes()
    assert size == len(data) + len(side)
    assert data[36:] == sample()[0][36:]
    assert side[36:] == sample()[1][36:]


def test_standalone_sparse_unpack_and_cache_identity(tmp_path, monkeypatch):
    root = tmp_path / "kaldi/context/zh"
    for name in (lm.WORDS, lm.OLD + "/words.txt"):
        path = root / name
        path.parent.mkdir(parents=True)
        path.write_text("".join(f"{word} {i}\n" for i, word in enumerate(WORDS)))
    (root / lm.OLD / "G.fst").write_bytes(b"first-pass")
    monkeypatch.setattr(fit.kaldi_news, "SOURCES", {})
    monkeypatch.setattr(
        fit.kaldi_news, "_corpus", lambda _, news_stride=1: ROWS + NEWS if news_stride else ROWS
    )
    seed = tmp_path / "zh_lm"
    fit.pack(root, seed)
    side = (seed / small_zh.PRIOR).read_bytes()
    (seed / small_zh.PRIOR).unlink()
    with pytest.raises(ValueError, match="prior"):
        small_zh.unpack(seed, root, tmp_path)
    (seed / small_zh.PRIOR).write_bytes(side)
    monkeypatch.setattr(fit.kaldi_news, "_corpus", lambda _: pytest.fail("Read training text"))

    def compile_asset(command, check):
        assert check
        if command[0].name == "arpa-to-const-arpa":
            assert "\\4-grams:" in command[-2].read_text()
        command[-1].write_bytes(b"compiled")

    monkeypatch.setattr(small_zh.subprocess, "run", compile_asset)
    cache = small_zh.unpack(seed, root, tmp_path)
    assert lm._checked(root, cache).read_bytes() == b"compiled"
    with pytest.raises(ValueError, match="Mismatched"):
        lm.build(root, cache)


def test_sparse_does_not_overwrite_thinned_or_full_seed(tmp_path):
    from experiments.asr import small_bundle

    with pytest.raises(ValueError, match="sparse-zh"):
        small_bundle.build(tmp_path / "bad", 200, sparse_zh=True, news_stride=2)
    for name in (small_zh.STRIDE, small_zh.PRIOR, small_zh.NAME):
        target = tmp_path / name
        target.write_bytes(b"keep")
        with pytest.raises(FileExistsError):
            fit.pack(tmp_path, tmp_path)
        assert target.read_bytes() == b"keep"
        target.unlink()
