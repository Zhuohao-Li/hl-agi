from types import SimpleNamespace

import pytest

from experiments.asr import kaldi_breakdown as report
from experiments.asr import kaldi_data, kaldi_official


def test_verified_export_and_nested_blind_count(tmp_path, monkeypatch):
    rows = [
        (tmp_path / "1.wav", "A BIG DOG", "en", "1-2-1"),
        (tmp_path / "2.wav", "MY CAT", "en", "1-2-2"),
        (tmp_path / "3.wav", "A DOG", "en", "1-2-3"),
    ]
    sample = SimpleNamespace(__name__="asr.kaldi_blind", _manifest=lambda: [("en", 1)])
    monkeypatch.setattr(kaldi_official, "EARLIER", [sample])
    monkeypatch.setattr(kaldi_official, "records", lambda lang: rows)
    kaldi_official._write(tmp_path, "en", rows)
    hyps = {
        "official-en-0000-000000": ["a", "dog"],
        "official-en-0001-000001": ["my", "cat"],
        "official-en-0002-000002": [],
    }
    scores = report.score(tmp_path, "en", hyps)
    table = list(report.summarize(scores))
    assert [(r["sample"], r["clips"], r["reference"], r["final"]) for r in table] == [
        ("blind", 1, 2, 0),
        ("new", 2, 5, 3),
    ]
    with pytest.raises(ValueError, match="independent"):
        report.score(tmp_path, "en", {})
    data = tmp_path / "en/data/official/text"
    data.write_text(data.read_text().replace("cat", "dog"))
    with pytest.raises(ValueError, match="source"):
        report.score(tmp_path, "en", hyps)


def test_compare_by_true_corpus_id():
    before = {"lang": "zh", "id": "zh-0000", "reference": 3, "seed": 1}
    after = {"sample": "blind", "id": "BAC009S0764W0121", "reference": 3, "final": 0}
    assert report.paired([after], [before]) == [{**before, "id": after["id"], "final": 0}]
    with pytest.raises(ValueError, match="mismatch"):
        report.paired([after], [before, before])
    with pytest.raises(ValueError, match="mismatch"):
        report.paired([after], [{**before, "reference": 2}])
    with pytest.raises(ValueError, match="Incomplete"):
        report.paired([after], [])
    with pytest.raises(ValueError, match="Duplicate"):
        report.paired([after, after], [before])


@pytest.fixture
def official(tmp_path, monkeypatch):
    rows = [(tmp_path / f"{i}.wav", "Cat", "en", f"1-2-{i}") for i in range(2)]
    monkeypatch.setattr(kaldi_official, "records", lambda lang: rows)
    kaldi_official._write(tmp_path, "en", rows)
    return tmp_path / "en/data/official"


def test_before_and_after_feature_extraction(tmp_path, official):
    ids = report.verify_export(tmp_path, "en")
    assert list(ids.values()) == ["1-2-0", "1-2-1"]
    with pytest.raises(ValueError, match="feats.scp"):
        report.verify_export(tmp_path, "en", require_features=True)
    (official / "feats.scp").write_text("".join(f"{u} feature\n" for u in ids))
    assert report.verify_export(tmp_path, "en", require_features=None) == ids
    with pytest.raises(ValueError, match="cmvn.scp"):
        report.verify_export(tmp_path, "en")
    cmvn = official / "cmvn.scp"
    cmvn.write_text("".join(f"{u.rsplit('-', 1)[0]} stats\n" for u in ids))
    assert report.verify_export(tmp_path, "en", require_features=True) == ids
    cmvn.write_text(cmvn.read_text().replace("0001", "0002"))
    with pytest.raises(ValueError, match="cmvn.scp"):
        report.verify_export(tmp_path, "en")


@pytest.mark.parametrize("name", ["utt2spk", "spk2utt"])
def test_mismatched_groups_with_same_number_of_keys(tmp_path, official, name):
    path = official / name
    keys, values = zip(*(line.split() for line in path.read_text().splitlines()), strict=True)
    path.write_text(f"{keys[0]} {values[1]}\n{keys[1]} {values[0]}\n")
    with pytest.raises(ValueError, match="independent"):
        report.verify_export(tmp_path, "en")


def test_extra_record_with_reused_speaker(tmp_path, official):
    for name in ("utt2spk", "wav.scp", "text", "id_map.tsv"):
        path = official / name
        path.write_text(path.read_text() + "extra official-en-0000\n")
    with pytest.raises(ValueError, match="number"):
        report.verify_export(tmp_path, "en")


def test_blind_rejects_missing_keys_and_same_length_label_swap(tmp_path, monkeypatch):
    rows = [(tmp_path / "a.wav", "甲乙", "zh", "zh-0000")]
    monkeypatch.setattr(report.kaldi_blind, "records", lambda: rows)
    kaldi_data.write_rows(
        "zh", tmp_path / "zh", "blind", [(rows[0][0], "甲乙", "blind-zh-000", "zh-0000")]
    )
    baseline = [("seed", {"blind-zh-000-000000": []})]
    assert report.checked_blind(tmp_path, "zh", iter(baseline)) == baseline
    with pytest.raises(ValueError, match="Incomplete"):
        report.checked_blind(tmp_path, "zh", baseline + [("second", {})])
    text = tmp_path / "zh/data/blind/text"
    text.write_text(text.read_text().replace("甲", "乙"))
    with pytest.raises(ValueError, match="source"):
        report.checked_blind(tmp_path, "zh", baseline)
