import wave

import numpy as np
import pytest

from experiments.asr import kaldi_speed as speed


@pytest.mark.parametrize("step", [9, 11])
def test_speed_timing_and_band_limit(step):
    t = np.arange(16000) / 16000

    def tone(freq):
        return speed.resample(20000 * np.sin(2 * np.pi * freq * t), step)

    x = tone(500)
    assert 0 <= len(x) * step - 160000 < step
    assert abs(np.argmax(abs(np.fft.rfft(x))) * 16000 / len(x) - 500 * step / 10) < 1
    if step == 11:
        assert np.std(tone(7900)) < np.std(x) * 0.05


def test_training_only_speaker_and_transcript_mapping(tmp_path):
    wav = tmp_path / "base.wav"
    with wave.open(str(wav), "wb") as src:
        src.setparams((1, 2, 16000, 0, "NONE", ""))
        src.writeframes(bytes(321 * 2))
    row = (wav, "word", "23", "23-01")
    rows = speed.augment(tmp_path, [row], 1)
    assert rows[0] == row
    assert [r[1:] for r in rows[1:]] == [("word", f"sp{i}-23", f"sp{i}-23-01") for i in (9, 11)]
    for path, *_ in rows:
        with wave.open(str(path), "rb") as src:
            assert src.getparams()[:3] == (1, 2, 16000)
