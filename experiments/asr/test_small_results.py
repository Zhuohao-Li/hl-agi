"""Verify paired error counts against the full model's committed results."""

import csv
from pathlib import Path

import pytest

from experiments.asr import kaldi_impact

HERE = Path(__file__).parent


def _read(name, key):
    with (HERE / name).open() as stream:
        rows = list(csv.DictReader(stream))
    keyed = {tuple(r[k] for k in key): r for r in rows}
    assert len(rows) == len(keyed)
    return keyed


@pytest.mark.parametrize(
    "lang,model,col,n,old,new",
    [("en", "deep", "single", 2564, 280, 313), ("zh", "context", "blend", 1735, 228, 227)],
)
def test_small_confirm(lang, model, col, n, old, new):
    key = ("lang", "split", "id")
    small = _read(f"small-confirm-{lang}.csv", key)
    baseline = _read(f"kaldi-{model}-{lang}-confirm.csv", key)
    assert len(small) == 120 and small.keys() == baseline.keys()
    for k, row in small.items():
        assert row["reference"] == baseline[k]["reference"]
        assert row["full"] == baseline[k][col]
        assert abs(int(row["recognized"]) - int(row["reference"])) <= int(row["final"])
    assert kaldi_impact.impact(small.values(), lang, "full", "final")[:3] == (n, old, new)
    if lang == "en":
        for variant, count in (("frequency", 334), ("suffix", 320)):
            assert sum(int(row[variant]) for row in small.values()) == count


@pytest.mark.parametrize(
    "lang,clips,n,old,new,changes",
    [("en", 2620, 52576, 6254, 6601, (7, 1, 32)), ("zh", 7176, 104765, 17090, 17098, (7, 3, 10))],
)
def test_small_official(lang, clips, n, old, new, changes):
    key = ("lang", "sample", "speaker")
    small = _read(f"small-official-{lang}.csv", key)
    baseline = _read(f"kaldi-official-{lang}.csv", key)
    assert small.keys() == baseline.keys()
    assert sum(int(row["clips"]) for row in small.values()) == clips
    for k, row in small.items():
        assert row["reference"] == baseline[k]["reference"]
        assert row["clips"] == baseline[k]["clips"]
        assert row["full"] == baseline[k]["final"]
        assert abs(int(row["recognized"]) - int(row["reference"])) <= int(row["final"])
    summary = kaldi_impact.impact(small.values(), lang, "full", "final", grouped=True)
    assert summary[:4] == (n, old, new, changes)
