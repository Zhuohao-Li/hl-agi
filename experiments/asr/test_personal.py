import numpy as np
import pytest

from experiments.asr.export_voice import compile_voice
from experiments.asr.listen import load, predict
from experiments.asr.mixture import Mixture
from experiments.asr.personal import Speaker, transcript_path
from experiments.asr.speech import Speech


def voice():
    mean = np.random.default_rng(123).normal(size=(2, 7, 39))
    m = Mixture(mean, np.ones_like(mean), np.full((2, 7), 0.5))
    model = Speech("en", range(2), [("one", (0,), 2), ("two", (1,), 3)], mixture=m)
    return compile_voice(model, context=bytes([1, 0, 0xD2] + [0] * 19))


def test_alignment_prefers_fewer_gaps_then_fewer_phrases():
    table = {("a",): (1,), ("a", "b"): (1, 2), ("b", "c"): (2, 3)}
    path, missing = transcript_path(table, list("abc"))
    assert missing == 0 and path.tolist() == [0, 1, 0, 2, 3, 0]
    path, missing = transcript_path(table, list("abx"))
    assert missing == 1 and path.tolist() == [0, 1, 2, 0, *([-1] * 6), 0]
    with pytest.raises(ValueError):
        transcript_path(table, ["none"])


def test_resume_correction_with_unknown_word_and_tied_neighbors(tmp_path):
    p = tmp_path / "voice" / "me.bin"
    raw = voice()
    user = Speaker(raw, p)
    x = np.random.default_rng(10).normal(size=5400)
    assert user.predict(x) == " ".join(predict(load(raw), x))
    assert not p.exists()
    assert user.correct(x, "one unknown two") == 1
    assert user.group[7] == 1 and user.mass[1] > 0
    assert user.mass.sum() <= len(x) // 80 - 6
    saved = p.read_bytes()
    assert any(user.shift.ravel()) and len(saved) < 512
    copy = Speaker(raw, p)
    np.testing.assert_array_equal(copy.model.mean, user.model.mean)
    np.testing.assert_array_equal(copy.mass, user.mass)
    with pytest.raises(ValueError):
        copy.correct(x, "unlisted")
    assert p.read_bytes() == saved
    copy.correct(x, "two")
    assert copy.mass.sum() > user.mass.sum()
    with pytest.raises(ValueError, match="different voice"):
        Speaker(raw + b"changed", p)
