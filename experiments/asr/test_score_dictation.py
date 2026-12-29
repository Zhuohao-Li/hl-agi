import pytest

from experiments.asr import score_dictation as batch


class Replay:
    voice = None

    def __init__(self):
        self.inputs = []

    def observe(self, wav):
        return wav

    def decode(self, wav, notes=None):
        history = list(notes.past) if notes is not None else []
        self.inputs.append((wav, history))
        return history[-1].split() if history else []


def test_score_before_correction_and_never_cross_speakers(monkeypatch):
    engine = Replay()
    monkeypatch.setattr(batch, "_engine", lambda lang: engine)
    monkeypatch.setattr(batch.listen, "read_wav", lambda path: path)
    monkeypatch.setattr(batch.listen, "predict", lambda *args: [])
    rows = [(0, "a", "key1", "one"), (1, "b", "key2", "one two")]
    result = batch._session(("en", "s1", rows))
    assert engine.inputs == [("a", []), ("a", []), ("b", []), ("b", ["one"])]
    assert result[1][1][4:8] == [2, 2, 2, 1]
    engine.inputs.clear()
    batch._session(("en", "s2", rows[:1]))
    assert engine.inputs == [("a", []), ("a", [])]
    engine.inputs.clear()
    frozen = batch._session(("en", "", rows))
    assert engine.inputs == [("a", []), ("b", [])]
    assert frozen[1][1][7:9] == ["", ""]


def test_no_scoring_unknown_split():
    with pytest.raises(ValueError):
        batch._tasks("test")


def test_replay_requires_the_pinned_dictionary(monkeypatch, tmp_path):
    monkeypatch.setattr(batch.pronounce, "CACHE", tmp_path)
    with pytest.raises(ValueError, match="dictionary"):
        batch._tasks("holdout")
