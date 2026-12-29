"""Audit the published comparisons offline, including references the decoder cannot emit."""

import csv
from collections import Counter
from pathlib import Path

import pytest


def rows(name):
    with Path(__file__).with_name(name + ".csv").open() as f:
        return {(r["lang"], r["id"]): r for r in csv.DictReader(f)}


def test_independent_recordings_and_reproduced_baseline():
    earlier = rows("pilot")
    pilot = rows("paired-pilot")
    held = rows("confirmation")
    dev = rows("paired-dev")
    assert len(dev) == 24 and len(pilot) == 40 and len(held) == 100
    assert not (held.keys() & pilot.keys() or (held.keys() | pilot.keys()) & dev.keys())
    assert earlier.keys() == pilot.keys()
    for key, row in earlier.items():
        assert row["reference"] == pilot[key]["reference"]
        assert row["edits"] == pilot[key]["baseline"]


@pytest.mark.parametrize(
    "lang,expected", [("zh", (721, 325, 652, 558, 536)), ("en", (880, 157, 843, 710, 700))]
)
def test_totals(lang, expected):
    clips = [r for (code, _), r in rows("confirmation").items() if code == lang]
    assert len(clips) == 50
    columns = ("reference", "unreachable", "baseline", "compact", "larger")
    total = Counter()
    for row in clips:
        vals = {key: int(row[key]) for key in columns}
        assert 0 <= vals["unreachable"] <= min(vals[k] for k in ("reference", "compact", "larger"))
        total.update(vals)
    assert tuple(total[k] for k in columns) == expected
