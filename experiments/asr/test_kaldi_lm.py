"""Check the serialized language model using only tiny synthetic transcripts."""

import math
import sys

import pytest

from experiments.asr import english_text, kaldi_lm, mandarin_text


def _dictionary(root, contents):
    path = root / "data/local/dict/lexicon.txt"
    path.parent.mkdir(parents=True)
    path.write_text(contents, encoding="utf-8")


def _read_arpa(path, order):
    """Parse the emitted log10 values independently of the estimator."""
    lines = iter(path.read_text(encoding="utf-8").splitlines())
    assert next(lines) == "\\data\\"
    counts = []
    for n in range(1, order + 1):
        title, count = next(lines).split("=")
        assert title == f"ngram {n}"
        counts.append(int(count))

    probs, weights = {}, {}
    for n, count in enumerate(counts, 1):
        assert next(lines) == ""
        assert next(lines) == f"\\{n}-grams:"
        for _ in range(count):
            fields = next(lines).split()
            gram = tuple(fields[1 : n + 1])
            assert len(gram) == n and gram not in probs
            assert "<s>" not in gram[1:] and "</s>" not in gram[:-1]
            if n > 1:
                assert gram[:-1] in probs and gram[1:] in probs
            probs[gram] = 10 ** float(fields[0])
            assert 0 < probs[gram] <= 1
            if n < order and gram[-1] != "</s>":
                assert len(fields) == n + 2
                weights[gram] = 10 ** float(fields[-1])
                assert 0 < weights[gram] <= 1
            else:
                assert len(fields) == n + 1
    assert list(lines) == ["", "\\end\\"]
    return probs, weights


@pytest.mark.parametrize("order", [2, 3])
def test_discount_pruning_and_normalization(tmp_path, monkeypatch, order):
    _dictionary(tmp_path, "<unk> SPN\na AH\nb B\nc K\nd D\n")
    texts = ["A b"] * 4 + ["a c"] + ["D b"] * 3
    monkeypatch.setattr(english_text, "sentences", lambda: texts)
    path = kaldi_lm.build("en", tmp_path, order, min_bigram=2, min_trigram=2)
    probs, weights = _read_arpa(path, order)
    assert probs["<s>",] == pytest.approx(1e-99, abs=1e-105)
    assert ("a", "c") not in probs  # The singleton is pruned.
    # b has two distinct predecessors, with seven observed bigrams plus the
    # unknown bucket. Trigram models use predecessor counts for lower orders.
    assert probs["b",] == pytest.approx(2 / 8)
    kept = (4 - 0.75) / 5 if order == 2 else (1 - 0.75) / 2
    assert weights["a",] == pytest.approx(1 - kept)
    assert probs["a", "b"] == pytest.approx(kept + (1 - kept) * 2 / 8)
    if order == 3:
        assert weights["<s>", "a"] == pytest.approx(0.35)
        assert probs["<s>", "a", "b"] == pytest.approx(0.65 + 0.35 * probs["a", "b"])

    def probability(gram):
        if gram in probs:
            return probs[gram]
        # Missing arcs must back off to strictly shorter histories.
        return weights[gram[:-1]] * probability(gram[1:])

    events = ["a", "b", "c", "d", "</s>", "<unk>"]
    for context in [(), *weights]:
        total = math.fsum(probability((*context, word)) for word in events)
        assert total == pytest.approx(1.0, abs=1e-7)

    original = path.read_bytes()
    texts.reverse()
    kaldi_lm.build("en", tmp_path, order, min_bigram=2, min_trigram=2)
    assert path.read_bytes() == original


@pytest.mark.parametrize(
    "lang,source,text,lexicon,expected",
    [
        ("zh", mandarin_text, "你 好 啊", "你 n i3\n好 h ao3\n", ("你", "好", "<unk>")),
        ("en", english_text, "I’M HERE now!", "i'm AY M\nhere HH IH R\n", ("i'm", "here", "<unk>")),
    ],
)
def test_cli_tokenization_and_unknowns(
    tmp_path, monkeypatch, lang, source, text, lexicon, expected
):
    _dictionary(tmp_path, "<unk> SPN\n" + lexicon)
    monkeypatch.setattr(source, "sentences", lambda: [text] * 6)
    monkeypatch.setattr(sys, "argv", ["kaldi_lm", lang, str(tmp_path), "--order", "3"])
    kaldi_lm.main()
    probs, _ = _read_arpa(tmp_path / "data/local/lm3.arpa", 3)
    assert expected in probs
    assert {w for gram in probs for w in gram} == {"<s>", "</s>", *expected}


def test_unpruned_output_preserves_the_first_pass_arpa(tmp_path, monkeypatch):
    _dictionary(tmp_path, "<unk> SPN\n你 n i3\n好 h ao3\n")
    monkeypatch.setattr(mandarin_text, "sentences", lambda: ["你好"])
    original = kaldi_lm.build("zh", tmp_path, 3)
    before = original.read_bytes()
    dense = original.with_name("dense.arpa")
    path = kaldi_lm.build("zh", tmp_path, 3, min_bigram=1, min_trigram=1, output=dense)
    assert path == dense and original.read_bytes() == before
    assert ("<s>", "你", "好") not in _read_arpa(original, 3)[0]
    assert ("<s>", "你", "好") in _read_arpa(dense, 3)[0]


def test_bad_dictionary_or_counts(tmp_path, monkeypatch):
    _dictionary(tmp_path, "<unk> SIL\n")
    with pytest.raises(ValueError, match="SPN"):
        kaldi_lm.build("zh", tmp_path, 2)
    with pytest.raises(ValueError, match="min_bigram"):
        kaldi_lm.build("zh", tmp_path, 3, min_bigram=3, min_trigram=2)
    monkeypatch.setattr(kaldi_lm, "_lexicon", lambda _: {"<unk>": "<unk>"})
    monkeypatch.setattr(mandarin_text, "sentences", lambda: [" "])
    with pytest.raises(ValueError, match="Empty training"):
        kaldi_lm.build("zh", tmp_path, 2)
