"""All examples are synthetic. No dictionary, recordings or network required."""

import numpy as np
import pytest

from experiments.asr import match
from experiments.asr.book import Book
from experiments.asr.online_match import BUDGET, Templates


def clip(freq=170, length=2400):
    t = np.arange(length) / 8000
    return np.sin(2 * np.pi * (freq * t + 80 * t**2)).astype(np.float32)


def test_start_empty_correct_relabel_and_resume():
    model = Templates()
    first, second = clip(), clip(500)
    assert model.rank(first) == []
    assert model.correct(first, "开灯")
    assert model.rank(first) == [(0.0, "开灯")]
    saved = model.dump()
    assert not model.correct(first, "开灯")
    assert model.dump() == saved
    assert model.correct(second, "lights off")
    assert model.correct(first, "lights on")
    assert len(model.items) == 2
    restored = Templates.restore(model.dump())
    assert restored.dump() == model.dump()
    assert restored.rank(first)[0] == (0.0, "lights on")
    assert restored.rank(second)[0] == (0.0, "lights off")
    assert restored.rank(clip(220)) == model.rank(clip(220))


def test_save_uncertain_correct_prediction_only(monkeypatch):
    model = Templates()
    monkeypatch.setattr(model, "_rank", lambda code: [(9.0, "A"), (10.0, "B")])
    assert not model.correct(clip(), "A")
    monkeypatch.setattr(model, "_rank", lambda code: [(9.5, "A"), (10.0, "B")])
    assert model.correct(clip(), "A")


def test_long_recordings_stay_in_budget():
    model = Templates()
    for i in range(8):
        assert model.correct(clip(110 + i * 50, 48_000), str(i))
        assert len(model.dump()) <= BUDGET
    assert len(model.items) < 8
    assert Templates.restore(model.dump()).items[-1].text == "7"


def test_reject_invalid_data():
    model = Templates()
    with pytest.raises(ValueError):
        model.correct(clip(), "  ")
    with pytest.raises(ValueError):
        model.rank(clip(length=48_001))
    with pytest.raises(ValueError):
        model.rank(np.zeros(2400))
    model.correct(clip(), "测试")
    saved = model.dump()
    for blob in (Book().dump(), saved[:6], saved[:-1], saved + b"!", bytes(BUDGET + 1)):
        with pytest.raises(ValueError):
            Templates.restore(blob)


@pytest.mark.parametrize("method", [match.distances, match.uniform_distances])
def test_delta_tracks_have_the_same_scale_and_require_matching_widths(method):
    a = np.full((3, 26), -128, dtype=np.int8)
    b = np.full((2, 26), 127, dtype=np.int8)
    assert method(a, [b])[0] == 255**2
    with pytest.raises(ValueError):
        method(a, [b[:, :13]])
