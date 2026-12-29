import csv
from collections import Counter
from pathlib import Path

from experiments.asr.speakers import mapping


def read(name):
    with Path(__file__).with_name(name + ".csv").open() as f:
        return list(csv.DictReader(f))


def test_user_history_and_frozen_reference():
    reference = {r["id"]: r for r in read("holdout")}
    prior = Counter()
    speakers = mapping()
    rows = read("profile-test")
    assert len(rows) == len(reference) == 200
    for r in rows:
        key = r["id"]
        baseline = reference.pop(key)
        assert r["frozen"] == baseline["small"]
        assert r["reference"] == baseline["reference"]
        assert 0 <= int(r["skipped"]) <= int(r["reference"])
        assert r["speaker"] == (speakers[key] if r["lang"] == "zh" else key.split("-")[0])
        person = (r["lang"], r["speaker"])
        assert int(r["prior_clips"]) == prior[person]
        if not prior[person]:
            assert r["online"] == r["frozen"]
        prior[person] += 1
    assert len(prior) == 60 and not reference
    assert any(r["reference"] == r["skipped"] for r in rows)
