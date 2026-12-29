"""Synthetic pitch trajectories only. No speech data or stored models."""

import numpy as np
import pytest

from experiments.asr.articulation import measure
from experiments.asr.tones import (
    frame_costs,
    prepare,
    syllable_cost,
    syllable_costs,
    third_tone_sandhi,
)


def _features(hz):
    return {"f0": np.asarray(hz), "voicing": np.ones(len(hz)), "db": np.zeros(len(hz))}


@pytest.mark.parametrize(
    ("tone", "notes"),
    [(1, [0, 0, 0]), (2, [0, -0.5, 6]), (3, [0, -4, 2]), (4, [6, 3, 0])],
)
def test_pitch_and_audio_contours(tone, notes):
    # Run through the public waveform measurement API, including boundary frames.
    time = np.linspace(0, 2, 24 * 80)
    hz = 150 * 2 ** (np.interp(time, [0, 1, 2], notes) / 12)
    audio = np.sin(np.cumsum(2 * np.pi * hz / 8000))
    features = measure(audio)
    frame = frame_costs(features)
    assert frame.shape == (24, 6)
    assert np.all((frame >= 0) & (frame <= 1))
    assert np.argmin(frame.mean(axis=0)) == tone
    np.testing.assert_array_equal(frame[:, [0, 5]], 0.5)
    costs = syllable_costs(prepare(features), 0, 24)
    assert np.argmin(costs) == tone
    assert costs[tone] == syllable_cost(features, 0, 24, tone)
    assert costs[0] == costs[5] == 0.5


def test_octave_spike_and_speaker_register():
    pitch = np.linspace(100, 150, 23)
    baseline = _features(pitch)
    doubled = _features(pitch * 2)
    np.testing.assert_allclose(frame_costs(baseline), frame_costs(doubled), atol=1e-6)
    doubled["f0"][10] *= 2
    assert np.argmin(syllable_costs(doubled, 0, 23)) == 2


def test_low_half_third_and_high_level_across_syllables():
    features = _features(np.r_[np.full(24, 200), np.zeros(8), np.linspace(150, 130, 24)])
    assert np.argmin(syllable_costs(features, 0, 28)) == 1
    assert np.argmin(syllable_costs(features, 28, 56)) == 3
    np.testing.assert_array_equal(frame_costs(features)[24:32], 0.5)
    np.testing.assert_array_equal(syllable_costs(features, 24, 32), 0.5)


def test_weak_missing_and_unvoiced_pitch_is_neutral():
    features = _features([0, np.nan, 120, 120, 120])
    features["db"][2:4] = -60
    features["voicing"][-1] = 0.1
    np.testing.assert_array_equal(frame_costs(features), 0.5)
    np.testing.assert_array_equal(syllable_costs(features, 0, 5), 0.5)
    assert frame_costs(_features([])).shape == (0, 6)
    assert syllable_cost(_features([120]), 0, 1, 2) == 0.5


def test_word_local_sandhi_and_invalid_inputs():
    assert third_tone_sandhi([3, 3, 4, 3, 5]) == (2, 3, 4, 3, 5)
    assert third_tone_sandhi([]) == ()
    with pytest.raises(ValueError, match="Tone"):
        syllable_cost(_features([100]), 0, 1, 6)
    with pytest.raises(ValueError, match="interval"):
        syllable_cost(_features([100]), 0, 2, 1)
    with pytest.raises(ValueError, match="matching"):
        frame_costs({"f0": [110, 120], "voicing": [1], "db": [0]})
