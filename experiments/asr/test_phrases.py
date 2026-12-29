"""Small training-only phrase inventories with no dataset or download."""

from types import SimpleNamespace

import numpy as np
import pytest

from experiments.asr import phrases


def _model():
    return SimpleNamespace(
        lang="zh",
        entries=[
            ("是", (0,), 1),
            ("事", (0,), 1),
            ("情", (1,), 1),
            ("天", (2,), 1),
            ("地", (3,), 1),
        ],
    )


def _cost(*states):
    matrix = np.full((len(states), 13), 1000, dtype=np.float32)
    matrix[np.arange(len(states)), states] = 0
    return matrix


def test_joint_path_changes_homophone_and_keeps_paused_fallback():
    corpus = ["事情"] * 10 + ["是"] * 12
    base = phrases.mandarin(_model(), corpus, limit=0)
    joint = phrases.mandarin(_model(), corpus, limit=1)
    assert len(base.words) == 2 and len(joint.words) == 3
    assert base.predict(_cost(1, 2, 3, 4, 5, 6)) == ["是", "情"]
    assert joint.predict(_cost(1, 2, 3, 4, 5, 6)) == ["事", "情"]
    assert joint.predict(_cost(1, 2, 3, 0, 4, 5, 6)) == ["是", "情"]


def test_contiguous_phrases_through_four_chars_and_stable_pruning():
    texts = ["天 地 事 情"] * 4 + ["天地"] * 3 + ["天是"] * 2
    full = phrases.mandarin(_model(), texts)
    small = phrases.mandarin(_model(), reversed(texts), limit=2)
    assert set(map(len, full.spelling)) == {1, 2, 3, 4}
    assert len(small.words) == len(set(small.words)) == 6
    assert full.words[:6] == small.words
    np.testing.assert_equal(full.penalty[:6], small.penalty)


def test_no_crossing_missing_characters_or_sentence_boundaries(monkeypatch):
    monkeypatch.setattr(
        phrases,
        "lexicon",
        lambda names, lang: {
            "事": ("shi",),
            "是": ("shi",),
            "情": ("qing",),
            "天": ("tian",),
            "地": ("di",),
            "晴": ("qing",),
            "外": ("wai",),
        },
    )
    texts = ["天", "晴", "天外晴"] * 10 + ["天晴"]
    vocab = phrases.mandarin(_model(), texts)
    assert set(vocab.spelling) == {("天",), ("晴",)}
    assert vocab.predict(_cost(4, 5, 6)) == ["晴"]


def test_invalid_input():
    with pytest.raises(ValueError):
        phrases.mandarin(_model(), [])
    with pytest.raises(ValueError):
        phrases.mandarin(_model(), ["天地"], limit=-1)
    with pytest.raises(ValueError):
        phrases.mandarin(SimpleNamespace(lang="en"), ["天地"])
