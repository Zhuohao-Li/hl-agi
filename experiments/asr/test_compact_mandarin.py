"""Keep the compact Mandarin development comparison on the original audio splits."""

import csv
from pathlib import Path

import pytest

HERE = Path(__file__).parent


def _rows(name):
    with (HERE / name).open() as stream:
        return list(csv.DictReader(stream))


def test_development_baseline_uses_the_same_recordings_and_character_counts():
    records = _rows("compact-zh-dev.csv")
    assert len(records) == len({r["id"] for r in records}) == 156
    for split, source, key, count in (
        ("validation", "mmi-validation-zh.csv", "mmi4_refined", 36),
        ("confirm", "mmi4-refined-confirm-zh.csv", "isolated", 120),
    ):
        rows = [r for r in records if r["split"] == split]
        control = {r["id"]: (r["reference"], r[key]) for r in _rows(source)}
        assert len(control) == len(rows) == count
        assert {r["id"]: (r["reference"], r["v5"]) for r in rows} == control


@pytest.mark.parametrize(
    "key,validation,confirm,exact,mean",
    [
        ("v5", 36, 166, 77, 9.6181),
        ("e8", 40, 169, 77, 9.9784),
        ("e8_stride", 41, 165, 77, 9.8128),
        ("fine", 38, 165, 77, 9.6701),
        ("fine_stride", 41, 160, 77, 9.5655),
        ("tiny", 48, 185, 73, 10.8583),
        ("tiny_wiener", 49, 187, 72, 10.9095),
        ("merge55", 49, 183, 74, 10.7957),
        ("merge55_coarse", 51, 184, 72, 10.8288),
        ("merge575", 49, 180, 71, 10.6861),
        ("finer575", 49, 184, 72, 10.8714),
        ("full65166", 48, 182, 73, 10.7903),
        ("domain", 51, 185, 72, 10.9499),
        ("segment575", 50, 189, 72, 11.0953),
        ("segment_dual", 42, 160, 78, 9.7394),
        ("pair575", 49, 188, 71, 11.0290),
    ],
)
def test_compact_mandarin_development_counts(key, validation, confirm, exact, mean):
    rows = _rows("compact-zh-dev.csv")
    for group, length, edits in [("validation", 553, validation), ("confirm", 1735, confirm)]:
        selected = [r for r in rows if r["split"] == group]
        assert sum(int(r["reference"]) for r in selected) == length
        assert min(int(r[key]) for r in selected) >= 0
        assert sum(int(r[key]) for r in selected) == edits
    assert sum(int(r[key]) == 0 for r in rows) == exact
    assert round(100 * sum(int(r[key]) / int(r["reference"]) for r in rows) / len(rows), 4) == mean
