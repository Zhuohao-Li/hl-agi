"""Synthetic Mandarin training text for word induction and ARPA checks."""

from itertools import pairwise

import pytest

from experiments.asr import kaldi_words as words

LINES = ["甲中国乙丙", "甲中国丙乙", "丙中国乙甲", "乙中国甲丙"] * 5


def test_best_partition_can_reject_a_longer_prefix():
    gains = {"北京大": 3, "北京": 2, "大学": 2, "北京大学": 3.5}
    assert words.segment("到北京大学", gains) == ["到", "北京", "大学"]
    assert words.segment("新词", gains) == ["新", "词"]
    assert words.segment("", gains) == []


def test_proposals_need_both_phones_and_varied_neighbors():
    chars = set("".join(LINES))
    assert set(words._propose(LINES, chars)) == {"中国"}
    assert not words._propose(LINES, chars - {"国"})
    assert not words._propose(["甲中国乙丙"] * 20, chars)
    assert not words._propose(LINES[:4], chars)


def test_word_backoff_is_normalized_and_retains_singletons():
    vocab = {w: w for w in ["甲", "乙", "中", "国", "中国", "<unk>"]}
    levels, backoff = words._estimate(LINES, vocab, {"中国": 2})
    uni, _, tri = levels
    assert ("丙",) not in uni
    assert all(uni[w,] > 0 for w in vocab)
    assert ("甲", "中国", "乙") in tri
    assert sum(uni.values()) == pytest.approx(1)
    for lower, upper in pairwise(levels):
        for prefix in {key[:-1] for key in upper}:
            explicit = [key for key in upper if key[:-1] == prefix]
            remainder = 1 - sum(lower[key[1:]] for key in explicit)
            total = sum(upper[key] for key in explicit) + backoff[prefix] * remainder
            assert total == pytest.approx(1)


def test_build_extends_pronunciations_without_changing_phone_groups(monkeypatch, tmp_path):
    monkeypatch.setattr(words.mandarin_text, "sentences", lambda: LINES)
    base = tmp_path / "data/local/dict"
    base.mkdir(parents=True)
    original = "<unk> SPN\n甲 j ia3\n乙 i3\n丙 b ing3\n中 zh ong1\n国 g uo2\n"
    (base / "lexicon.txt").write_text(original, encoding="utf-8")
    files = {
        "nonsilence_phones": "j\nia3\ni3\nb\ning3\nzh\nong1\ng\nuo2\n",
        "silence_phones": "SIL\nSPN\n",
        "optional_silence": "SIL\n",
        "extra_questions": "SIL SPN\nong1\nuo2\ni3 ia3 ing3\n",
    }
    for name, text in files.items():
        (base / f"{name}.txt").write_text(text)
    path = words.build(tmp_path)
    assert path == base.parent / "lm_words.arpa"
    arpa = path.read_text(encoding="utf-8")
    assert "\t甲 中国 乙\n" in arpa and arpa.endswith("\\end\\\n")
    target = base.parent / "dict_words"
    for name, text in files.items():
        assert (target / f"{name}.txt").read_text() == text
    assert "中国 zh ong1 g uo2" in (target / "lexicon.txt").read_text(encoding="utf-8").splitlines()
    assert (base / "lexicon.txt").read_text(encoding="utf-8") == original
    (target / "lexiconp.txt").write_text("stale\n")
    assert words.build(tmp_path).read_text(encoding="utf-8") == arpa
    assert "中国 1.0\tzh ong1 g uo2" in (target / "lexiconp.txt").read_text(encoding="utf-8")
