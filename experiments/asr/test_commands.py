"""Exercise the isolated-word recognizer with synthetic waveforms only."""

import wave

import numpy as np
import pytest

from experiments.asr import commands
from experiments.asr.online_match import BUDGET, Templates


def _samples():
    time = np.arange(3200) / 8000
    return 0.8 * np.sin(2 * np.pi * (150 * time + 100 * time**2))


@pytest.mark.parametrize("lang", ["zh", "en"])
def test_initial_prediction_uses_only_handwritten_paths(lang):
    samples, memory = _samples(), Templates()
    costs = commands.rules(samples, lang)
    assert len(costs) == 10
    assert set(commands.WORDS[lang]) == {w for _, w in costs}
    assert costs == sorted(costs)
    best = costs[0][1]
    assert commands.predict(samples, lang, memory) == (best, "", best)
    assert not memory.items


def test_combination_keeps_unseen_labels_and_exact_corrections():
    candidates = [(4.0, "1"), (7.0, "2")]
    assert commands.combine(candidates, [(210.0, "2")]) == "1"
    assert commands.combine(candidates, [(0.0, "2")]) == "2"
    assert commands.combine([], [(12.0, "2")]) == "2"
    assert commands.combine([], []) == ""


def test_cli_prints_before_feedback_then_restores_memory(tmp_path, capsys, monkeypatch):
    wav = tmp_path / "sample.wav"
    with wave.open(str(wav), "wb") as audio:
        audio.setparams((1, 2, 8000, 0, "NONE", ""))
        audio.writeframes((_samples() * 32767).astype("<i2").tobytes())
    memory = tmp_path / "new" / "memory.bin"
    args = [str(wav), "--lang", "en", "--memory", str(memory)]
    commands.main(args)
    baseline = capsys.readouterr().out
    assert "templates=-" in baseline and not memory.exists()
    label = "0" if "combined=0" not in baseline else "1"
    original = Templates.correct

    def checked_update(self, samples, word):
        assert capsys.readouterr().out == baseline
        return original(self, samples, word)

    monkeypatch.setattr(Templates, "correct", checked_update)
    commands.main([*args, "--correct", label])
    blob = memory.read_bytes()
    assert capsys.readouterr().out == f"updated=1 bytes={len(blob)}\n"
    assert 0 < len(blob) <= BUDGET
    commands.main(args)
    assert f"templates={label} combined={label}" in capsys.readouterr().out
    assert memory.read_bytes() == blob
    with pytest.raises(SystemExit):
        commands.main([str(wav), "--lang", "zh", "--memory", str(memory)])
    assert "separate memory" in capsys.readouterr().err


def test_invalid_feedback_is_rejected_before_writing(tmp_path, capsys):
    memory = tmp_path / "memory"
    args = ["--lang", "en", "unused.wav"]
    with pytest.raises(SystemExit):
        commands.main([*args, "--correct", "0"])
    assert "requires --memory" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        commands.main([*args, "--memory", str(memory), "--correct", "大学"])
    assert "Expected one of" in capsys.readouterr().err
    assert not memory.exists()
