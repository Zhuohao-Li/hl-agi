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


def test_check_baselines_identical_by_utterance():
    with (HERE / "kaldi-check.csv").open() as stream:
        original = {
            (row["lang"], row["id"]): (
                row["reference"],
                row["large_fused" if row["lang"] == "en" else "direct_vote"],
            )
            for row in csv.DictReader(stream)
        }
    paired = {(r["lang"], r["id"]): (r["reference"], r["seed"]) for r in load("check")}
    assert paired == original
