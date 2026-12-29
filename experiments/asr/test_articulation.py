"""No recordings or fitted models are used in these checks."""

import numpy as np
import pytest

from experiments.asr.articulation import HOP, RATE, measure


def tone(hz, duration=0.4):
    t = np.arange(round(duration * RATE)) / RATE
    return np.sin(2 * np.pi * hz * t).astype("f")


def test_centered_frames_preserve_pauses_and_partial_last_hop():
    x = np.zeros(20 * HOP + 1, "f")
    x[7 * HOP] = 1
    tracks = measure(x)
    assert all(track.shape == (21,) for track in tracks.values())
    assert tracks["db"].argmax() == 7
    assert tracks["db"][0] == tracks["db"][-1] == -80
    assert tracks["flux"][0] == 0


def test_quiet_and_dc_inputs():
    for n in [1, HOP, RATE]:
        tracks = measure(np.full(n, 0.2, "f"))
        assert np.all(tracks.pop("db") == -80)
        for track in tracks.values():
            assert np.all(track == 0)


@pytest.mark.parametrize("invalid", [[], [np.nan], [np.inf], np.zeros((100, 2))])
def test_invalid_audio(invalid):
    with pytest.raises(ValueError):
        measure(invalid)


@pytest.mark.parametrize("hz", [85, 137, 213, 330])
def test_pitch_and_gain(hz):
    signal = tone(hz)
    tracks = measure(signal)
    core = slice(3, -3)
    assert tracks["voicing"][core].min() > 0.98
    np.testing.assert_allclose(tracks["f0"][core], hz, atol=1)
    np.testing.assert_allclose(tracks["centroid"][core], hz, atol=2)
    np.testing.assert_allclose(tracks["zcr"][core], 2 * hz / RATE, atol=0.01)
    quieter = measure(signal / 8)
    for key in tracks:
        np.testing.assert_allclose(tracks[key], quieter[key], atol=1e-5)


@pytest.mark.parametrize("f1,f2", [(300, 2250), (700, 1200), (400, 950)])
def test_vowel_formants(f1, f2):
    # Harmonics of a 125 Hz source, shaped by two resonances and spectral tilt.
    vowel = np.zeros(3200)
    for hz in range(125, RATE // 2, 125):
        peaks = sum(1 / (1 + ((hz - center) / 120) ** 2) for center in (f1, f2))
        vowel += (peaks / hz) * tone(hz)
    tracks = measure(vowel / np.max(abs(vowel)))
    for key, freq in (("f0", 125), ("f1", f1), ("f2", f2)):
        assert np.median(tracks[key]) == pytest.approx(freq, abs=55)


def test_band_power_energy_and_spectral_transition():
    tracks = measure(np.r_[tone(300), 0.1 * tone(3200)])
    assert tracks["nasal"][10] > 0.95
    assert tracks["high"][60] > 0.99
    assert tracks["db"][60] == pytest.approx(-20, abs=0.1)
    assert tracks["f0"][60] == 0
    assert tracks["flux"][39:42].max() > 0.5
    assert tracks["flux"][10] < 0.01


def test_noise_is_unvoiced():
    tracks = measure(np.random.default_rng(42).uniform(-1, 1, RATE))
    assert np.all(tracks["f0"][3:-3] == 0)
    for key in ("voicing", "zcr", "high", "nasal", "flux"):
        assert np.all((0 <= tracks[key]) & (tracks[key] <= 1))
