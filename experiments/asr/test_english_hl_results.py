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
    _check_scores(
        rows,
        (
            ("extended", 654, 172, 8.7579),
            ("single", 660, 172, 8.8391),
            ("curve_fast", 648, 174, 8.6043),
            ("curve_single", 644, 177, 8.5863),
            ("previous", 643, 176, 8.5822),
            ("short_margin", 628, 177, 8.2626),
        ),
    )


def _check_scores(rows, expected):
    for name, errors, exact, mean in expected:
        values = [int(r[name]) for r in rows]
        assert min(values) >= 0 and sum(values) == errors and values.count(0) == exact
        rate = sum(int(r[name]) / int(r["reference"]) for r in rows) / len(rows)
        assert round(rate * 100, 4) == mean


def test_tiny_english_calibration_uses_the_same_probe():
    with Path(__file__).with_name("english-hl-tiny.csv").open() as f:
        rows = list(csv.DictReader(f))
    kaldi_clean_dev.check_ids("probe", [r["id"] for r in rows])
    with Path(__file__).with_name("english-hl-probe.csv").open() as f:
        for old, new in zip(csv.DictReader(f), rows, strict=True):
            assert (old["id"], old["reference"]) == (new["id"], new["reference"])
    _check_scores(rows, (("common", 808, 151, 10.3590), ("calibrated", 797, 159, 10.2746)))
    difference = [int(r["common"]) - int(r["calibrated"]) for r in rows]
    assert sum(d > 0 for d in difference) == 34
    assert sum(d < 0 for d in difference) == 27


def test_compact_reranking_scores_match_both_original_splits():
    with Path(__file__).with_name("english-hl-compact.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len({r["id"] for r in rows}) == 1025
    for split, reference in (("probe", 8089), ("select", 12313)):
        part = [r for r in rows if r["split"] == split]
        kaldi_clean_dev.check_ids(split, [r["id"] for r in part])
        assert sum(int(r["reference"]) for r in part) == reference
        with Path(__file__).with_name(f"english-hl-{split}.csv").open() as f:
            for previous, current in zip(csv.DictReader(f), part, strict=True):
                assert (previous["id"], previous["reference"]) == (
                    current["id"],
                    current["reference"],
                )
                if split == "probe":
                    assert previous["v5"] == current["v5"]
    _check_scores(
        rows,
        (
            ("v5", 1756, 394, 9.2697),
            ("previous", 1617, 422, 8.3995),
            ("both", 1591, 421, 8.3647),
            ("margin", 1581, 419, 8.3080),
            ("common", 1939, 362, 9.9651),
            ("arcs", 1920, 368, 9.9574),
            ("mid23", 1574, 421, 8.2694),
            ("long_margin", 1594, 423, 8.3595),
            ("rbalanced", 1919, 364, 9.9855),
            ("rextra", 1892, 369, 9.8219),
            ("extra_search", 1884, 369, 9.7976),
            ("plus", 1888, 368, 9.7744),
            ("cap", 1881, 368, 9.7515),
            ("cap_search", 1888, 368, 9.7725),
        ),
    )


def test_english_graph_interpolation_uses_matched_development_recordings():
    with Path(__file__).with_name("english-hl-graph.csv").open() as f:
        rows = list(csv.DictReader(f))
    with Path(__file__).with_name("english-hl-compact.csv").open() as f:
        control = list(csv.DictReader(f))
    for old, new in zip(control, rows, strict=True):
        for key in ("id", "split", "reference"):
            assert old[key] == new[key]
        assert old["extra_search"] == new["base100"]
    _check_scores(
        rows,
        (
            ("base460", 2035, 346, 10.7325),
            ("mix460", 2015, 347, 10.6899),
            ("base100", 1884, 369, 9.7976),
            ("mix100", 1890, 367, 9.8428),
        ),
    )
    for hours, split, base, mix, better, worse in (
        (460, "probe", 814, 803, 18, 7),
        (460, "select", 1221, 1212, 28, 20),
        (100, "probe", 749, 748, 9, 7),
        (100, "select", 1135, 1142, 14, 22),
    ):
        part = [r for r in rows if r["split"] == split]
        left, right = f"base{hours}", f"mix{hours}"
        assert sum(int(r[left]) for r in part) == base
        assert sum(int(r[right]) for r in part) == mix
        gains = [int(r[left]) - int(r[right]) for r in part]
        assert (sum(d > 0 for d in gains), sum(d < 0 for d in gains)) == (better, worse)


def test_english_acoustic_comparison_matches_independent_reranking_controls():
    with Path(__file__).with_name("english-hl-acoustic.csv").open() as f:
        rows = list(csv.DictReader(f))
    with Path(__file__).with_name("english-hl-compact.csv").open() as f:
        original = list(csv.DictReader(f))
    for before, after in zip(original, rows, strict=True):
        for key in ("split", "id", "reference", "mid23"):
            assert before[key] == after[key]
        assert before["extra_search"] == after["extra100"]
    _check_scores(
        rows,
        (
            ("wide50", 1542, 439, 7.9621),
            ("wide100", 1881, 366, 9.8348),
            ("wide27", 1555, 434, 8.0806),
        ),
    )
    for old, new, probe, select, improved, regressed in (
        ("mid23", "wide50", 629, 913, 22, 13),
        ("extra100", "wide100", 748, 1133, 17, 15),
        ("wide50", "wide27", 636, 919, 11, 18),
    ):
        errors, readers = Counter(), Counter()
        for row in rows:
            errors[row["split"]] += int(row[new])
            readers[row["id"].split("-")[0]] += int(row[old]) - int(row[new])
        assert dict(errors) == {"probe": probe, "select": select}
        assert len(readers) == 40
        assert sum(v > 0 for v in readers.values()) == improved
        assert sum(v < 0 for v in readers.values()) == regressed


def test_selection_compares_the_same_policies_on_other_recordings():
    with Path(__file__).with_name("english-hl-basis.csv").open() as f:
        probe = list(csv.DictReader(f))
    with Path(__file__).with_name("english-hl-select.csv").open() as f:
        rows = list(csv.DictReader(f))
    kaldi_clean_dev.check_ids("select", [r["id"] for r in rows])
    assert rows[0].keys() == probe[0].keys()
    assert {r["id"] for r in rows}.isdisjoint(r["id"] for r in probe)
    assert sum(int(r["reference"]) for r in rows) == 12313
    _check_scores(
        rows,
        (
            ("extended", 938, 244, 8.1068),
            ("single", 936, 247, 8.0829),
            ("curve_fast", 927, 246, 7.9570),
            ("curve_single", 925, 250, 7.9739),
            ("previous", 916, 256, 7.9124),
            ("short_margin", 909, 259, 7.9561),
        ),
    )
    gains = Counter()
    for row in probe + rows:
        gains[row["id"].split("-")[0]] += int(row["extended"]) - int(row["curve_single"])
    assert (len(gains), sum(gains.values())) == (40, 23)
    assert [sum(g > 0 for g in gains.values()), sum(g < 0 for g in gains.values())] == [17, 15]
    short = [r for r in probe + rows if int(r["reference"]) <= 10]
    assert len(short) == 272
    assert [sum(int(r[k]) for r in short) for k in ("reference", "curve_single", "previous")] == [
        1871,
        173,
        173,
    ]
