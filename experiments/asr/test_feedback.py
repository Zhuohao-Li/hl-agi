import numpy as np
import pytest

from experiments.asr.feedback import LIMIT, Feedback, fingerprint


def test_one_observation_roundtrip(tmp_path):
    x = fingerprint(np.random.default_rng(1).normal(size=4001))
    assert x.shape == (51, 32) and np.isfinite(x).all()
    mem = Feedback("zh")
    assert mem.past == [] and not mem.evidence(x)
    mem.observe(["你", "好"], x, ["?"] * 10 + ["SIL"] * 20 + ["I"] * 21)
    assert set(mem.cues) == {"I"} and mem.cues["I"][0] == 21
    assert mem.history()[1] == {("你", "好"): 1}
    p = tmp_path / "a" / "notes"
    mem.save(p)
    copy = Feedback.restore(p.read_bytes(), "zh")
    np.testing.assert_array_equal(copy.evidence(x)["I"], mem.evidence(x)["I"])
    assert mem.dump() == copy.dump()
    for blob in (p.read_bytes()[:-1], b"HLR1fake", b"unrelated"):
        with pytest.raises(ValueError):
            Feedback.restore(blob, "zh")
    with pytest.raises(ValueError):
        Feedback.restore(mem.dump(), "en")


def test_retention_and_word_boundaries():
    gen = np.random.default_rng(1)
    mem = Feedback("en")
    for i in range(20):
        x = gen.normal(size=(25, 32)).astype("f")
        mem.observe([str(i), "word"], x, [f"phone{j + i * 25}" for j in range(25)])
        assert len(mem.dump()) <= LIMIT
    assert len(mem.cues) <= 144
    assert all(first != "word" for first, second in mem.history()[1])


def test_highly_compressible_history_still_roundtrips():
    mem = Feedback("zh")
    for _ in range(10):
        mem.observe(["你好" * 1500], np.empty((0, 32)), ())
    assert 0 < len(mem.past) < 10
    assert Feedback.restore(mem.dump(), "zh").past == mem.past
