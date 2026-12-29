import wave

import numpy as np
import pytest

from experiments.asr import listen, speech
from experiments.asr.decode import decode
from experiments.asr.export_voice import compile_voice
from experiments.asr.fourbit import pack, unpack
from experiments.asr.language import fit_pairs
from experiments.asr.mixture import Mixture


def tiny(lang="en"):
    params = np.random.default_rng(782).normal(size=(2, 7, 39))
    model = Mixture(params, np.ones_like(params), np.full((2, 7), 0.5))
    entries = [("won", (0,), 2), ("one", (0,), 5), ("two", (1,), 3)]
    return speech.Speech(lang, range(2), entries, mixture=model)


def test_round_trip_keeps_best_homophone_and_phrase():
    model = tiny()
    pairs = fit_pairs(model.entries, [["one", "two"]] * 10)
    lang, params, labels, words, penalty = listen.load(compile_voice(model, pairs))
    assert lang == "en" and labels == ["one", "two", "one two"]
    assert words == [(1, 2, 3), (4, 5, 6), (1, 2, 3, 4, 5, 6)]
    assert penalty[2] < penalty[0] + penalty[1]
    m = unpack(pack(model.emissions))
    x = np.random.default_rng(46).normal(size=2000)
    warped = listen.features(x, lambda a: listen.emissions(a, *params))
    np.testing.assert_array_equal(warped, speech.frames(x, m))
    np.testing.assert_array_equal(listen.emissions(warped, *params), m(warped))
    with pytest.raises(ValueError):
        listen.load(model.dump())


def test_history_matches_reference_including_ties():
    words = [(1,), (1, 2), (2,), (2, 1, 2)]
    gen = np.random.default_rng(413)
    for _ in range(100):
        cost = gen.integers(0, 5, (25, 3)).astype("f")
        penalty = gen.integers(-1, 5, 4)
        assert listen.decode(cost, words, penalty) == decode(cost, words, penalty)


@pytest.mark.parametrize("rate", (8000, 16000))
def test_standalone_audio_matches_local_reader(tmp_path, rate):
    path = tmp_path / "a.wav"
    with wave.open(str(path), "wb") as f:
        f.setparams((1, 2, rate, 0, "NONE", ""))
        f.writeframes(
            np.random.default_rng(72).integers(-32768, 32768, 5003, dtype="<i2").tobytes()
        )
    x = listen.read_wav(path)
    np.testing.assert_array_equal(x, speech.read_wav(path))
    assert isinstance(listen.predict(listen.load(compile_voice(tiny())), x), list)
