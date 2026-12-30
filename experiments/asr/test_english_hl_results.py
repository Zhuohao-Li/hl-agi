"""Reconcile the transcript-free English experiment reports with their fixed splits."""

import csv
from collections import Counter
from pathlib import Path

from experiments.asr import kaldi_clean_dev


def test_english_probe():
    with Path(__file__).with_name("english-hl-probe.csv").open() as f:
        rows = list(csv.DictReader(f))
    kaldi_clean_dev.check_ids("probe", [r["id"] for r in rows])
    totals = Counter()
    gains = Counter()
    for row in rows:
        reader = row.pop("id").split("-")[0]
        counts = {k: int(v) for k, v in row.items()}
        assert min(counts.values()) >= 0 and counts["reference"] > 0
        totals.update(counts)
        gains[reader] += counts["v5"] - counts["extended"]
    assert dict(totals) == {
        "reference": 8089,
        "v5": 719,
        "arc_fast": 700,
        "class100": 690,
        "smbr": 691,
        "phrases": 672,
        "topic": 659,
        "extended": 654,
    }
    assert len(gains) == 40
    assert sum(g > 0 for g in gains.values()) == 27
    assert sum(g < 0 for g in gains.values()) == 9


def test_english_basis_and_reranking_share_the_same_control():
    with Path(__file__).with_name("english-hl-probe.csv").open() as f:
        control = list(csv.DictReader(f))
    with Path(__file__).with_name("english-hl-basis.csv").open() as f:
        rows = list(csv.DictReader(f))
    kaldi_clean_dev.check_ids("probe", [r["id"] for r in rows])
    gains = Counter()
    for row, previous in zip(rows, control, strict=True):
        for key in ("id", "reference", "extended"):
            assert row[key] == previous[key]
        gains[row["id"].split("-")[0]] += int(row["extended"]) - int(row["curve_single"])
    assert [sum(g > 0 for g in gains.values()), sum(g < 0 for g in gains.values())] == [16, 10]
    for name, errors, exact, mean in (
        ("extended", 654, 172, 8.7579),
        ("single", 660, 172, 8.8391),
        ("curve_fast", 648, 174, 8.6043),
        ("curve_single", 644, 177, 8.5863),
    ):
        values = [int(r[name]) for r in rows]
        assert min(values) >= 0 and sum(values) == errors and values.count(0) == exact
        rate = sum(int(r[name]) / int(r["reference"]) for r in rows) / len(rows)
        assert round(rate * 100, 4) == mean
