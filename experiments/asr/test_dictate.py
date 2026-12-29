import numpy as np
import pytest

from experiments.asr import dictate


class Echo:
    lang = "en"

    def predict(self, samples, notes):
        assert samples is not None
        return notes.past[-1].split() if notes.past else ["empty"]


def test_correct_after_print_and_reload(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(dictate.listen, "read_wav", lambda path: np.zeros(200))
    target = tmp_path / "speaker"
    dictate.run(Echo(), "1.wav", target, "Good morning")
    assert capsys.readouterr().out == "empty\n"
    before = target.read_bytes()
    dictate.run(Echo(), "2.wav", target)
    assert capsys.readouterr().out == "good morning\n"
    with pytest.raises(ValueError):
        dictate.run(Echo(), "3.wav", target, "???")
    assert target.read_bytes() == before
    with pytest.raises(ValueError):
        dictate.run(Echo(), "4.wav", None, "oops")


def test_no_write_if_audio_failed(tmp_path, monkeypatch):
    target = tmp_path / "notes"
    with pytest.raises(FileNotFoundError):
        dictate.run(Echo(), tmp_path / "missing.wav", target, "new")
    assert not target.exists()


def test_notes_cannot_change_another_language():
    engine = object.__new__(dictate.Dictation)
    engine.lang = "zh"
    with pytest.raises(ValueError):
        engine.decode(None, dictate.Feedback("en"))
