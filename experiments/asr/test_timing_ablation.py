"""Reconcile the timing pilot on readers reserved before consulting its errors."""

import csv
import hashlib
from pathlib import Path


def test_reader_partition_and_timing_totals():
    with Path(__file__).with_name("english-hl-timing.csv").open() as f:
        data = csv.DictReader(f)
        totals = {s: [0] * 10 for s in ("design", "hold")}
        readers = set()
        for row in data:
            reader = row["reader"]
            assert reader.isdecimal() and reader not in readers
            readers.add(reader)
            slot = hashlib.sha256(f"reduced-vowel:{reader}".encode()).digest()[0] % 5
            assert row["part"] == ("design" if slot < 3 else "hold")
            counts = [int(row[name]) for name in data.fieldnames[2:]]
            assert counts[0] == 2 and counts[1] > 0 and min(counts) >= 0
            group = totals[row["part"]]
            for i, count in enumerate(counts):
                group[i] += count
    assert len(readers) == 921
    assert totals == {
        "design": [1100, 8890, 1020, 1019, 1015, 1007, 1006, 1019, 1018, 1035],
        "hold": [742, 5833, 648, 642, 654, 644, 653, 643, 643, 654],
    }
