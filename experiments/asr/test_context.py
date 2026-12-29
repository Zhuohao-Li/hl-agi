"""Check speech-conditioned residuals without training files or the network."""

import numpy as np
import pytest

from experiments.asr.context import estimate
from experiments.asr.export_voice import compile_voice
from experiments.asr.listen import load, predict
from experiments.asr.mixture import Mixture
from experiments.asr.speech import Speech


def test_signed_context_shift_and_fallback():
    mean = np.zeros((1, 7, 39), "f")
    m = Mixture(mean, np.ones_like(mean), np.ones((1, 7)))
    model = Speech("en", range(2), [("ab", (0, 1), 4), ("b", (1,), 5)], mixture=m)
    # State 4 after state 3 gets a different correction than word-initial 4.
    records = bytes([4, 3, 0xD2] + [0] * 19 + [4, 0, 0x1F] + [0] * 19)
    voice = load(compile_voice(model, context=records))
    _, params, _, words, _ = voice
    assert words == [(1, 2, 3, 7, 5, 6), (8, 5, 6)]
    np.testing.assert_allclose(
        params[3][0][0, :, :2] - params[0][0, 4, :2], [[0.2, -0.3], [-0.1, 0.1]], atol=1e-6
    )
    assert isinstance(predict(voice, np.zeros(2000)), list)
    with pytest.raises(ValueError):
        compile_voice(model, context=records[:-1])
    with pytest.raises(ValueError):
        load(compile_voice(model, context=bytes(22)))


def test_learned_context_uses_alignment_positions():
    mean = np.zeros((1, 7, 39), "f")
    mean[0, :, 0] = np.arange(7) * 10
    m = Mixture(mean, np.ones_like(mean), np.ones((1, 7)))
    # Same phone twice, once after another phone, once after a boundary.
    path = np.array([0, 1, 2, 3, 4, 5, 6, 0, 4, 5, 6, 0], np.int32)
    x = np.repeat(mean[0, path], 50, axis=0)
    x[200:250, 1] += 1
    x[400:450, 1] -= 1
    raw = estimate(m, [(x, path)])
    table = {(a, b): q[0] >> 4 for a, b, *q in np.frombuffer(raw, "u1").reshape(-1, 22)}
    assert table[4, 3] == 3
    assert table[4, 0] == 13
    assert estimate(m, [(mean[0, path], path)]) == b""
