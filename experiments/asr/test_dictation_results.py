import csv
from collections import Counter
from pathlib import Path

from experiments.asr.feedback import LIMIT
from experiments.asr.score_dictation import FIELDS


def read(name):
    with Path(__file__).with_name(name + ".csv").open() as stream:
        return list(csv.DictReader(stream))


def test_replay_accounting_and_old_baseline():
    original = {r["id"]: r for r in read("holdout")}
    for split, expected in (
        ("dev", {"zh": (188, 135, 119, 98), "en": (501, 312, 285, 264)}),
        ("holdout", {"zh": (1438, 780, 663, 660), "en": (2161, 1319, 1261, 1263)}),
    ):
        rows = read("dictation-" + split)
        assert len(rows) == len({r["id"] for r in rows}) == (200 if split == "holdout" else 24)
        assert tuple(rows[0]) == FIELDS
        for lang in expected:
            history = Counter()
            totals = Counter()
            for row in rows:
                if row["lang"] != lang:
                    continue
                if split == "holdout":
                    base = original[row["id"]]
                    assert all(
                        base[key] == row[key] for key in ("lang", "reference", "wide", "seen_text")
                    )
                speaker = row["speaker"]
                assert speaker and int(row["prior_clips"]) == history[speaker]
                if not history[speaker]:
                    assert row["frozen"] == row["online"]
                assert 0 < int(row["notes_bytes"]) <= LIMIT
                history[speaker] += 1
                for key in ("reference", "wide", "frozen", "online"):
                    totals[key] += int(row[key])
            assert tuple(totals.values()) == expected[lang]
            assert len(history) == (1 if split == "dev" else {"zh": 20, "en": 40}[lang])
