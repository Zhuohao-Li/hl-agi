"""Training-free fixtures for ASR hypothesis scoring and serialization."""

import math

import pytest

from experiments.asr import english_text, mandarin_text
from experiments.asr.ngram import END, Ngram, fit


def test_exact_interpolation_and_sentence_boundaries(monkeypatch):
    monkeypatch.setattr(english_text, "sentences", lambda: ["Red blue"] * 4)
    model = fit("en")
    # Three equally frequent events, plus half a count for the unknown bucket.
    prior = 4 / 12.5
    observed = (4 - 0.75) / 4
    assert model.unigram("red") == pytest.approx(-math.log(prior))
    assert model.cost("red", "blue") == pytest.approx(-math.log(observed + (1 - observed) * prior))
    assert model.cost("blue", "red") == pytest.approx(-math.log((1 - observed) * prior))
    assert model.cost(None, "red") < model.cost(None, "blue")
    assert model.cost("blue", END) < model.cost("red", END)
    assert model.score(["red", "blue"]) < model.score(["blue", "red"])
    assert model.score([]) == model.cost(None, END)


@pytest.mark.parametrize("limit", [0, 2, 100])
def test_normalized_after_word_and_pair_pruning(monkeypatch, limit):
    texts = ["甲乙丙"] * 8 + ["甲乙丁"] * 5 + ["甲丁"] * 2 + ["甲丙戊"]
    monkeypatch.setattr(mandarin_text, "sentences", lambda: texts)
    model = fit("zh", limit=limit, vocab_limit=3)
    # 甲, 乙, 丙 survive. 丁, 戊 and any entirely unseen character share one bucket.
    events = ["甲", "乙", "丙", "?", END]
    assert model.unigram("丁") == model.unigram("?")
    assert model.unigram("戊") == model.unigram("?")
    assert sum(math.exp(-model.unigram(w)) for w in events) == pytest.approx(1)
    for left in [None, "甲", "乙", "丙", "?"]:
        assert sum(math.exp(-model.cost(left, w)) for w in events) == pytest.approx(1)
    for word in events:
        assert model.cost("?", word) == model.unigram(word)
        if not limit:
            assert model.cost("甲", word) == model.unigram(word)


@pytest.mark.parametrize(
    "lang,source,text,words",
    [
        ("en", english_text, "I’M here!", ["i'm", "here"]),
        ("zh", mandarin_text, "你 好。", ["你", "好"]),
    ],
)
def test_standalone_roundtrip_and_tokenization(monkeypatch, lang, source, text, words):
    monkeypatch.setattr(source, "sentences", lambda: [text] * 3)
    model = fit(lang)
    monkeypatch.setattr(source, "sentences", lambda: pytest.fail("unexpected corpus read"))
    restored = Ngram.load(model.dump())
    assert restored.lang == lang and restored.dump() == model.dump()
    assert restored.score(words) == model.score(words)
    a, b = words
    assert restored.score(words) == restored.cost(None, a) + restored.cost(a, b) + restored.cost(
        b, END
    )
    assert restored.score(words) < restored.score(["?", "?"])


def test_deterministic_ties_and_invalid_inputs(monkeypatch):
    texts = ["now or never", "never or now"] * 3
    monkeypatch.setattr(english_text, "sentences", lambda: texts)
    blob = fit("en", limit=1).dump()
    texts.reverse()
    assert fit("en", limit=1).dump() == blob
    for corrupted in [b"", blob[4:], blob[:-1], b"HLN1xyz"]:
        with pytest.raises(ValueError):
            Ngram.load(corrupted)
    texts.clear()
    with pytest.raises(ValueError, match="No training"):
        fit("en")
    with pytest.raises(ValueError, match="limit"):
        fit("zh", limit=-1)
    with pytest.raises(ValueError, match="limit"):
        fit("en", vocab_limit=65536)
    with pytest.raises(ValueError, match="en or zh"):
        fit("fr")
