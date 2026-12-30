from types import SimpleNamespace

import pytest

from experiments.asr import kaldi_breakdown as report
from experiments.asr import kaldi_official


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
