"""Handwritten readings and short synthetic transcripts only."""

import pytest

from experiments.asr import kaldi_spell as spell


@pytest.fixture
def index(monkeypatch):
    readings = {
        "已": "yi3",
        "以": "yi3",
        "经": "jing1",
        "景": "jing3",
        "点": "dian3",
        "甲": "jia3",
        "乙": "yi3",
        "丙": "bing3",
        "A": "yi3",
        "错": "yi",
    }
    monkeypatch.setattr(spell.pinyin_rules, "entries", lambda: readings)

    def make(*lines):
        monkeypatch.setattr(spell.mandarin_text, "sentences", lambda: list(lines))
        return spell.build()

    return make


def test_exact_ratio_and_single_pseudocount(index):
    original = list("以景")
    for seen, threshold in [(0, 50), (1, 100)]:
        low = index(*(["已经"] * (threshold - 1) + ["以景"] * seen))
        high = index(*(["已经"] * threshold + ["以景"] * seen))
        assert spell.correct(original, low) == original
        assert spell.correct(original, high) == list("已经")
        assert spell.correct(list("已经"), high) == list("已经")
    assert original == list("以景")


def test_protected_span_can_start_before_and_end_inside_a_pair(index):
    notes = index(*(["已经"] * 100), "甲乙丙以")
    assert spell.correct(list("甲乙丙以景"), notes) == list("甲乙丙以景")
    assert spell.correct(list("乙丙以景"), notes) == list("乙丙已经")


def test_pairs_and_protection_do_not_cross_sentence_boundaries(index):
    separate = index(*(["已", "经"] * 100))
    assert spell.correct(list("以景"), separate) == list("以景")
    notes = index(*(["已经"] * 100), "甲以", "景丙")
    assert spell.correct(list("甲以景丙"), notes) == list("甲已经丙")


def test_overlap_prefers_more_evidence_and_never_rewrites_twice(index):
    notes = index(*(["已经"] * 100 + ["景点"] * 50))
    assert spell.correct(list("以景点"), notes) == list("已经点")
    other = index(*(["已经"] * 50 + ["景点"] * 100))
    assert spell.correct(list("以经点"), other) == list("以景点")


@pytest.mark.parametrize("unknown", ["<unk>", "A", "english", "错", "未", "甲乙", "?", ""])
def test_unknowns_are_never_pronounced_or_skipped(index, unknown):
    notes = index(*(["已经"] * 100))
    original = [unknown, "景", "以", unknown, "景"]
    assert spell.correct(original, notes) == original
    assert spell.correct([], notes) == []
