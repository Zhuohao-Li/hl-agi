import wave

import numpy as np
import pytest

from experiments.asr.acoustic import RATE, features, read_wav


def write_pcm(path, data, width=2, channels=1, rate=RATE):
    with wave.open(str(path), "wb") as file:
        file.setparams((channels, width, rate, 0, "NONE", "not compressed"))
        file.writeframes(data)


@pytest.mark.parametrize("width", [1, 2, 3, 4])
def test_pcm_scale_and_sign(tmp_path, width):
    path = tmp_path / "sample.wav"
    scale = 1 << (8 * width - 1)
    values = [-scale, -scale // 2, 0, scale // 2, scale - 1]
    data = b"".join(
        (v + (128 if width == 1 else 0)).to_bytes(width, "little", signed=width > 1) for v in values
    )
    write_pcm(path, data, width=width)
    result = read_wav(path)
    assert result.dtype == np.float32
    np.testing.assert_allclose(result, np.array(values) / scale)


def test_resample_stereo_rejects_aliases(tmp_path):
    # A 6 kHz component must not fold back to 2 kHz in the 8 kHz result.
    t = np.arange(1600) / 16000
    low = np.sin(2 * np.pi * 500 * t)
    high = np.sin(2 * np.pi * 6000 * t)
    stereo = (np.column_stack((low, high)) * 16384).astype("<i2")
    path = tmp_path / "stereo.wav"
    write_pcm(path, stereo.tobytes(), channels=2, rate=16000)
    result = read_wav(path)
    assert result.shape == (800,)
    np.testing.assert_allclose(result[16:-16], 0.25 * low[::2][16:-16], atol=0.005)


def test_invalid_and_empty_wav(tmp_path):
    path = tmp_path / "empty.wav"
    for payload in (b"", b"not audio"):
        path.write_bytes(payload)
        with pytest.raises(ValueError):
            read_wav(path)
    write_pcm(path, b"")
    with pytest.raises(ValueError):
        read_wav(path)


@pytest.mark.parametrize(
    "signal",
    [[], [0, 1] * 40, np.zeros(RATE), np.ones(RATE), np.full(RATE, np.nan), np.zeros((800, 2))],
)
def test_reject_invalid_or_silent_audio(signal):
    with pytest.raises(ValueError):
        features(signal)


def test_gain_and_outer_silence_do_not_change_features():
    t = np.arange(3200) / RATE
    signal = np.sin(2 * np.pi * (135 * t + 200 * t**2))
    first = features(np.pad(signal, (400, 800)))
    second = features(np.pad(signal * 0.25, (1200, 1200)))
    assert first.dtype == np.int8 and first.shape == (27, 13)
    np.testing.assert_array_equal(first, second)
    assert first[:5, -1].mean() < 0 < first[-5:, -1].mean()  # Rising pitch.
    falling = features(signal[::-1])
    assert falling[:5, -1].mean() > 0 > falling[-5:, -1].mean()


def test_internal_pause_survives_trimming():
    tone = np.sin(2 * np.pi * 200 * np.arange(1600) / RATE)
    result = features(np.concatenate((tone, np.zeros(800), tone)))
    energy, slope = result[:, 10:12].T
    assert energy[len(energy) // 2] < energy[4]
    assert slope.min() < 0 < slope.max()
