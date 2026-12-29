"""Verify split isolation and Kaldi mappings entirely with synthetic records."""

import sys

import pytest

from experiments.asr import aishell_train, fresh, holdout, kaldi_data, libri_train


def _mapping(directory, name):
    lines = (directory / name).read_text(encoding="utf-8").splitlines()
    assert lines == sorted(lines)
    sep = "\t" if name == "id_map.tsv" else " "
    entries = dict(line.split(sep, 1) for line in lines)
    assert len(entries) == len(lines)
    return entries


@pytest.mark.parametrize(
    ("lang", "source", "label", "expected"),
    [
        ("zh", aishell_train, "你好， 世界！", "你 好 世 界"),
        ("en", libri_train, "I’M Here!", "i'm here"),
    ],
)
def test_default_excludes_all_held_speech_and_exports_only_twelve_dev(
    tmp_path, monkeypatch, lang, source, label, expected
):
    rows = [
        (tmp_path / f"{i}.wav", label, speaker, str(i))
        for i, speaker in enumerate(["30", "dev", "3", "30"] + ["dev"] * 13)
    ]
    monkeypatch.setattr(source, "records", lambda: rows)
    monkeypatch.setattr(holdout, "records", lambda: pytest.fail("unexpected holdout access"))
    monkeypatch.setattr(fresh, "records", lambda: pytest.fail("unexpected fresh access"))
    monkeypatch.setattr(sys, "argv", ["kaldi_data", lang, str(tmp_path)])
    kaldi_data.main()
    data = tmp_path / "data"
    assert {p.name for p in data.iterdir()} == {"train", "dev"}
    train_ids = {"0", "2", "3"}
    dev_ids = {"1", *(str(i) for i in range(4, 15))}
    for split, ids in (("train", train_ids), ("dev", dev_ids)):
        directory = data / split
        original = _mapping(directory, "id_map.tsv")
        paths = _mapping(directory, "wav.scp")
        text = _mapping(directory, "text")
        speakers = _mapping(directory, "utt2spk")
        groups = _mapping(directory, "spk2utt")
        assert set(original.values()) == ids
        assert paths.keys() == text.keys() == speakers.keys() == original.keys()
        assert {u: s for s, utts in groups.items() for u in utts.split()} == speakers
        for utt, source_id in original.items():
            row = rows[int(source_id)]
            assert paths[utt] == str(row[0].resolve())
            assert speakers[utt] == row[2] and utt.startswith(row[2] + "-")
            assert text[utt] == expected


@pytest.mark.parametrize(("split", "source"), [("holdout", holdout), ("fresh", fresh)])
def test_explicit_evaluation_is_per_utterance_and_never_opens_training(
    tmp_path, monkeypatch, split, source
):
    def forbidden():
        pytest.fail("unrequested split accessed")

    for module in (aishell_train, libri_train, holdout, fresh):
        monkeypatch.setattr(module, "records", forbidden)
    rows = [
        (tmp_path / "a.wav", "A", "en", "id1"),
        (tmp_path / "b.wav", "不", "zh", "id2"),
        (tmp_path / "c.wav", "B", "en", "id3"),
    ]
    monkeypatch.setattr(source, "records", lambda: rows)
    monkeypatch.setattr(sys, "argv", ["kaldi_data", "en", str(tmp_path), "--split", split])
    kaldi_data.main()
    directory = tmp_path / "data" / split
    assert list(directory.parent.iterdir()) == [directory]
    assert set(_mapping(directory, "text").values()) == {"a", "b"}
    assert set(_mapping(directory, "id_map.tsv").values()) == {"id1", "id3"}
    assert len(set(_mapping(directory, "utt2spk").values())) == 2


def test_duplicate_ids_are_not_silently_dropped(tmp_path, monkeypatch):
    row = (tmp_path / "a.wav", "hello", "1", "duplicate")
    monkeypatch.setattr(kaldi_data, "_rows", lambda *_: [row, row])
    with pytest.raises(ValueError, match="repeated ID"):
        kaldi_data.export("en", tmp_path, "train")
    assert not (tmp_path / "data").exists()
