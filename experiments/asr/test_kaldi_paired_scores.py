"""Check archived aggregate results without the private local audio cache."""

import csv
from pathlib import Path

import pytest

HERE = Path(__file__).parent


def load(split):
    with (HERE / f"kaldi-scale-{split}.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert {r["split"] for r in rows} == {split}
    assert len({(r["lang"], r["id"]) for r in rows}) == len(rows)
    assert {r["lang"] for r in rows} == {"zh", "en"}
    return rows


@pytest.mark.parametrize(
    ("split", "n", "english", "mandarin"),
    [
        ("dev", 12, (501, 102, 107, 96, 93), (188, 95, 93, 94, 86)),
        ("validation", 36, (697, 153, 143, 131, 106), (553, 140, 118, 125, 114)),
        ("holdout", 100, (2161, 451, 436, 415, 368), (1438, 413, 391, 346, 341)),
        ("fresh", 100, (1925, 486, 466, 440, 372), (1470, 514, 498, 466, 475)),
        ("check", 40, (867, 198, 189, 176, 153), (590, 171, 167, 147, 138)),
    ],
)
def test_paired_totals(split, n, english, mandarin):
    records = load(split)
    for lang, expected in [("en", english), ("zh", mandarin)]:
        rows = [r for r in records if r["lang"] == lang]
        assert len(rows) == n
        for key, count in zip(
            ("reference", "seed", "seed_rule", "expanded", "expanded_rule"), expected, strict=True
        ):
            assert all(int(r[key]) >= int(key == "reference") for r in rows)
            assert sum(int(r[key]) for r in rows) == count


@pytest.mark.parametrize("split", ["check", "holdout", "fresh"])
def test_baselines_identical_by_utterance(split):
    suffix = "" if split == "check" else "-isolated"
    with (HERE / f"kaldi-{split}{suffix}.csv").open() as stream:
        original = {
            (row["lang"], row["id"]): (
                row["reference"],
                row["large_fused" if row["lang"] == "en" else "direct_vote"],
            )
            for row in csv.DictReader(stream)
        }
    paired = {(r["lang"], r["id"]): (r["reference"], r["seed"]) for r in load(split)}
    assert paired == original


@pytest.mark.parametrize("lang,counts", [("en", (37, 0, 3)), ("zh", (17, 1, 2))])
def test_individual_speaker_outcomes(lang, counts):
    from collections import Counter

    from experiments.asr.kaldi_audit import identify

    deltas = Counter()
    seen = set()
    for row in load("holdout") + load("fresh"):
        if row["lang"] != lang:
            continue
        key, speaker = identify(lang, row["id"])
        assert key not in seen
        seen.add(key)
        deltas[speaker] += int(row["seed"]) - int(row["expanded_rule"])
    outcomes = Counter((v > 0) - (v < 0) for v in deltas.values())
    assert (outcomes[1], outcomes[0], outcomes[-1]) == counts
