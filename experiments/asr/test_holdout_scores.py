import csv
from collections import Counter
from pathlib import Path

import pytest

from experiments.asr import audit_speech, sentences
from experiments.asr.score_voice import FIELDS


def test_reject_audio_reused_under_another_filename(monkeypatch):
    monkeypatch.setattr(sentences, "_pcm_digest", lambda p: p.split(".")[0])
    audit_speech.check_audio([("a.wav",)], [("b.wav",)])
    with pytest.raises(ValueError, match="training"):
        audit_speech.check_audio([("a.wav",)], [("a.copy.wav",)])
    with pytest.raises(ValueError, match="Repeated"):
        audit_speech.check_audio([], [("a.wav",), ("a.copy.wav",)])


def scores(name):
    with Path(__file__).with_name(name + ".csv").open() as f:
        return list(csv.DictReader(f))


def test_holdout_and_development_accounting():
    earlier = {r["id"] for name in ("pilot", "confirmation", "voice-dev") for r in scores(name)}
    assert len(earlier) == 164
    hold = scores("holdout")
    assert len(hold) == len({r["id"] for r in hold}) == 200
    assert not earlier.intersection(r["id"] for r in hold)
    for lang, expected in (
        ("zh", (1438, 1287, 1093, 873, 780, 77, 77, 2)),
        ("en", (2161, 2007, 1746, 1517, 1319, 292, 120, 0)),
    ):
        rows = [r for r in hold if r["lang"] == lang]
        assert len(rows) == 100
        total = Counter()
        for row in rows:
            v = {k: int(row[k]) for k in FIELDS}
            assert v["seen_text"] in (0, 1)
            for name in ("small", "wide"):
                assert 0 <= v[f"missing_{name}"] <= min(v["reference"], v[name])
            total.update(v)
        assert tuple(total[k] for k in FIELDS) == expected
