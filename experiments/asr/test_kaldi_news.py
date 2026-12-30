"""Synthetic Mandarin news, candidate batches and decoder scores only."""

import gzip
import math
from hashlib import sha256
from io import BytesIO

import numpy as np
import pytest

from experiments.asr import kaldi_news as news


@pytest.fixture
def corpus(tmp_path, monkeypatch):
    data = gzip.compress("甲乙丙，甲乙丙丁！2012年。\n".encode())
    monkeypatch.setattr(news, "SOURCES", {2012: sha256(data).hexdigest()})
    monkeypatch.setattr(news, "urlopen", lambda url, timeout: BytesIO(data))
    monkeypatch.setattr(news.mandarin_text, "sentences", lambda: ["甲乙", "乙丁"])
    return tmp_path


def test_subsample_only_news_and_skip_archives_at_stride_zero(corpus, monkeypatch):
    assert list(news._corpus(corpus, news_stride=2)) == ["甲乙", "乙丁", "甲乙丙", "二零一二年"]
    assert list(news._corpus(corpus, news_stride=3)) == ["甲乙", "乙丁", "甲乙丙丁"]
    monkeypatch.setattr(news, "_archive", lambda *a: pytest.fail("Unexpected news access"))
    assert list(news._corpus(corpus, news_stride=0)) == ["甲乙", "乙丁"]
    for bad in (True, -1, 1.1):
        with pytest.raises(ValueError, match="news stride"):
            list(news._corpus(corpus, news_stride=bad))


def test_build_once_and_keep_sentence_boundaries(corpus, monkeypatch):
    assert list(news._corpus(corpus)) == ["甲乙", "乙丁", "甲乙丙", "甲乙丙丁", "二零一二年"]
    path = news.build(corpus)
    monkeypatch.setattr(news, "_corpus", lambda folder: pytest.fail("unexpected corpus access"))
    assert news.build(corpus) == path
    table = news._load(path)
    assert news._load(path) is table
    counts = [int(v.sum()) for _, v in table]
    assert counts == [16, 11, 6, 3]
    for row in ("甲乙", "甲乙丙", "甲乙丙丁"):
        mixed = news._scores(table, ["乙丁", row, "丙甲"])
        assert mixed[1] == news._scores(table, [row])[0]
    assert news._scores(table, ["", "\0", "𠀀"]).tolist() == [0, 0, 0]
    assert news._scores(table, ["甲\0乙"])[0] == pytest.approx(
        news._scores(table, ["甲", "乙"]).sum()
    )


def test_smoothed_forward_and_reverse_probabilities(corpus, monkeypatch):
    monkeypatch.setattr(news, "_corpus", lambda folder: ["甲乙", "甲丙"])
    table = news._load(news.build(corpus))
    p, q = 3 / 7, 2 / 7
    left = p * (1 + 5 * q) / 7
    right = q * (1 + 5 * p) / 6
    np.testing.assert_allclose(news._scores(table, ["甲乙"]), [8 + 0.5 * math.log(left * right)])


def test_missing_or_invalid_archive_not_used(corpus, monkeypatch):
    monkeypatch.setattr(news, "urlopen", lambda *a, **k: BytesIO(b"not news"))
    with pytest.raises(ValueError, match="Unexpected"):
        news.build(corpus)
    assert not (corpus / news.INDEX).exists()
    (corpus / "news.2012.zh.shuffled.deduped.gz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Changed"):
        news.build(corpus)


def test_rerank_offline_and_keep_unknown_tokens(corpus, monkeypatch):
    news.build(corpus)
    monkeypatch.setattr(news, "_corpus", lambda folder: pytest.fail("unexpected corpus access"))

    adapted = {"a": True, "b": False, "c": False}
    monkeypatch.setattr(news.kaldi_gate, "by_utterance", lambda root, split: adapted)

    def paths(root, split, graph, scale, lmwt):
        if graph == "words":
            assert split == "dev"
            yield "a", 0, "丁乙甲", list("丁乙甲")
            yield "b", 0, "\0", ["<unk>"]
            yield "c", 0, "丁乙甲", list("丁乙甲")
        else:
            assert graph == "direct"
            good = {"a", "b"} if split == "dev" else {"c"}
            for utt in ("a", "b", "c"):
                yield utt, 0.01 if utt in good else 100, "甲乙丙", list("甲乙丙")

    monkeypatch.setattr(news.kaldi_context, "_paths", paths)
    assert news.predict(corpus, "dev", cache=corpus) == {
        "a": list("甲乙丙"),
        "b": ["<unk>"],
        "c": list("甲乙丙"),
    }
    adapted["missing"] = True
    with pytest.raises(ValueError, match="Lattices"):
        news.predict(corpus, "dev", cache=corpus)
    with pytest.raises(ValueError):
        news.predict(corpus, "../dev", cache=corpus)
