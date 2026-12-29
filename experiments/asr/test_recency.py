"""Synthetic voices exercise chronological corrections without a speech corpus."""

import numpy as np
import pytest

from experiments.asr import listen, pronounce
from experiments.asr.feedback import LIMIT, Feedback
from experiments.asr.recency import adapt, correct


def test_predict_before_correct_and_replay():
    base = "en", (), ["red", "bus", "a"], [(1,), (2,), (3,)], np.array([91, 94, 30])
    notes = Feedback("en")
    frames = np.array([[100, 0, 100, 100], [100, 100, 0, 100]])

    def predict(snapshot):
        _, _, names, paths, prices = snapshot
        return [names[i] for i in listen.decode(frames, paths, prices)]

    first = adapt(base, notes)
    assert first is base and predict(first) == ["red", "bus"]
    correct(notes, ["red", "bus", "a"])
    saved = notes.dump()
    second = adapt(base, notes)
    assert notes.dump() == saved
    assert second[1] is base[1] and predict(second) == ["red bus"]
    assert second[4][0] < 91 and second[4][2] == 30
    assert predict(first) == ["red", "bus"]
    assert base[2] == ["red", "bus", "a"]
    np.testing.assert_array_equal(base[4], [91, 94, 30])
    replay = adapt(base, Feedback.restore(saved, "en"))
    assert replay[:4] == second[:4]
    np.testing.assert_array_equal(replay[4], second[4])


def test_boundaries_decay_and_one_vote_per_line():
    base = "zh", (), list("红绿灯"), [(1,), (2,), (3,)], np.full(3, 130)
    notes = Feedback("zh")
    correct(notes, list("红灯红灯红灯"))
    correct(notes, list("绿灯"))
    _, _, names, paths, prices = adapt(base, notes)
    assert "灯 绿" not in names
    assert "红 灯 红 灯" in names and "红 灯 红 灯 红" not in names
    assert paths[names.index("红 灯")] == (1, 3)
    assert prices[names.index("红 灯")] > prices[names.index("绿 灯")]
    correct(notes, list("红灯"))
    _, _, names, _, prices = adapt(base, notes)
    assert prices[names.index("红 灯")] < prices[names.index("绿 灯")]


def test_new_pronunciation_reuses_neighbor_states(monkeypatch, tmp_path):
    monkeypatch.setattr(pronounce, "CACHE", tmp_path)
    (tmp_path / "cmudict.dict").touch()
    readings = {
        "pat": ("P", "AE", "T"),
        "cat": ("K", "AE", "T"),
        "cab": ("K", "AE", "B"),
        "pab": ("P", "AE", "B"),
        "bad": ("B", "AE", "D"),
    }
    monkeypatch.setattr(pronounce, "lexicon", lambda words, lang: {w: readings[w] for w in words})
    base = (
        "en",
        (),
        ["pat", "cat", "cab"],
        [
            (1, 2, 3, 40, 5, 60, 7, 8, 9),
            (10, 11, 12, 41, 5, 60, 7, 8, 9),
            (10, 11, 12, 41, 5, 61, 13, 14, 15),
        ],
        np.full(3, 100),
    )
    notes = Feedback("en")
    correct(notes, ["pab", "cat", "bad"])
    _, _, names, paths, _ = adapt(base, notes)
    new = (1, 2, 3, 40, 5, 61, 13, 14, 15)
    assert paths[names.index("pab")] == new
    assert paths[names.index("pab cat")] == new + base[3][1]
    assert "bad" not in names and "cat bad" not in names


def test_missing_dictionary_stays_offline(monkeypatch, tmp_path):
    monkeypatch.setattr(pronounce, "CACHE", tmp_path)
    monkeypatch.setattr(
        pronounce, "lexicon", lambda *_: pytest.fail("Unexpected dictionary access")
    )
    base = "zh", (), list("红灯"), [(1,), (2,)], np.full(2, 120)
    notes = Feedback("zh")
    correct(notes, list("红灯亮"))
    assert adapt(base, notes)[2] == ["红", "灯", "红 灯"]
    with pytest.raises(ValueError):
        adapt(base, Feedback("en"))


def test_text_only_retention_and_validation():
    notes = Feedback("en")
    notes.observe(["earlier"], np.ones((1, 32)), ["AH"])
    center = notes.cues["AH"][1].copy()
    for n in range(90):
        correct(notes, ["word", str(n)])
    assert len(notes.past) == 80 and notes.past[0] == "word 10"
    assert len(notes.dump()) <= LIMIT
    assert list(notes.cues) == ["AH"] and notes.cues["AH"][0] == 1
    np.testing.assert_array_equal(notes.cues["AH"][1], center)
    saved = notes.dump()
    with pytest.raises(TypeError):
        correct(notes, "raw")
    for invalid in ([""], ["two words"], [None]):
        with pytest.raises(ValueError):
            correct(notes, invalid)
    correct(notes, [])
    assert notes.dump() == saved
