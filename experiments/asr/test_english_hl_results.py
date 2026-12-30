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
