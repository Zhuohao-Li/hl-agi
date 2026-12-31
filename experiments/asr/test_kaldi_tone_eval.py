"""The tone rule must preserve the control transcripts, audio and adaptation gate."""

import pytest

from experiments.asr import kaldi_tone_eval as check


def test_isolated_audio_index(tmp_path):
    data = tmp_path / "inputs"
    files = {key: tmp_path / f"{key}.wav" for key in ("BAC1", "BAC2")}
    for path in files.values():
        path.touch()
    ids = check.inputs(data, files)
    assert list(ids.values()) == list(files)
    assert check.inputs(data, files) == ids
    assert (data / "utt2spk").read_text().splitlines() == [
        "clip0000-000000 clip0000",
        "clip0001-000001 clip0001",
    ]
    with pytest.raises(ValueError, match="order"):
        check.inputs(data, dict(reversed(files.items())))
    (data / "text").touch()
    with pytest.raises(ValueError, match="dedicated"):
        check.inputs(data, files)


@pytest.fixture
def paired(monkeypatch):
    gate = {"a": False, "b": True}
    monkeypatch.setattr(check.kaldi_gate, "by_utterance", lambda *_: gate)
    monkeypatch.setattr(check.kaldi_charlm, "rescore", lambda root, path, *_: path)
    monkeypatch.setattr(
        check.kaldi_charlm,
        "decode",
        lambda _, tag: {"a": ["甲"] if tag.suffix == ".si" else ["乙"], "b": ["乙"]},
    )
    return gate


def test_unadapted_branch_preserved(tmp_path, paired, monkeypatch):
    def rerank(_, split, archive, asset, *, compare):
        assert split == "tone" and compare
        assert archive.name == "decode_direct_tone"
        return {"a": ["乙"], "b": ["乙"]}, {"a": ["丙"], "b": ["丙"]}

    monkeypatch.setattr(check.kaldi_f0, "decode", rerank)
    before, after, gate = check.predict_pair(tmp_path, tmp_path, tmp_path)
    assert before == {"a": ["甲"], "b": ["乙"]}
    assert after == {"a": ["甲"], "b": ["丙"]}
    assert gate == paired


def test_calibration_cannot_change_control(tmp_path, paired, monkeypatch):
    monkeypatch.setattr(check.kaldi_f0, "decode", lambda *args, **kwargs: ({}, {}))
    with pytest.raises(ValueError, match="posterior"):
        check.predict_pair(tmp_path, tmp_path, tmp_path)


def test_references_require_both_predictions(tmp_path, monkeypatch):
    def references(_, complete):
        assert complete == {"id": ["甲"]}
        return {"id": ["乙", "丙"]}

    monkeypatch.setattr(check.dev, "references", references)
    ids, before, gate = {"a": "id"}, {"a": ["甲"]}, {"a": True}
    with pytest.raises(ValueError, match="coverage"):
        check.compare(tmp_path, ids, before, {}, gate)
    assert check.compare(tmp_path, ids, before, {"a": ["乙", "丙"]}, gate) == [
        ("id", 2, 2, 0, 1, 1)
    ]
