"""Cross-check published aggregate edits against every original clip and reference length."""

import csv
from pathlib import Path

import pytest

ROOT = Path(__file__).parent


def read(name):
    with (ROOT / f"{name}.csv").open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def keyed(rows):
    result = {(r["lang"], r["id"]): int(r["reference"]) for r in rows}
    assert len(result) == len(rows) and min(result.values()) > 0
    return result


@pytest.mark.parametrize("part", ["dev", "holdout", "fresh"])
def test_replay_includes_all_classic_utterances(part):
    previous = keyed(read(f"classic-{part}"))
    assert keyed(read(f"kaldi-{part}")) == previous
    if part != "dev":
        assert keyed(read(f"kaldi-{part}-isolated")) == previous


@pytest.mark.parametrize(
    ("lang", "suffix", "tokens", "baseline", "fused"),
    [
        ("zh", "", 2908, 703, 624),
        ("en", "", 4086, 1247, 903),
        ("zh", "-isolated", 2908, 999, 927),
        ("en", "-isolated", 4086, 1296, 937),
    ],
)
def test_both_partitions(lang, suffix, tokens, baseline, fused):
    rows = [
        r for p in ("holdout", "fresh") for r in read(f"kaldi-{p}{suffix}") if r["lang"] == lang
    ]
    assert len(keyed(rows)) == 200
    assert sum(int(r["reference"]) for r in rows) == tokens
    assert sum(int(r["sat"]) for r in rows) == baseline
    key = "direct_vote" if lang == "zh" else "large_fused"
    assert sum(int(r[key]) for r in rows) == fused
    for row in rows:
        assert all(
            int(row[k]) >= 0
            for k in ("sat", "rescored", "tuned", "vote", "direct", "direct_vote", "hl")
        )
        assert all(
            (row[k] != "") == (lang == "en") for k in ("vox", "large", "large_fused", "adapt_fused")
        )
        assert (row["words"] != "") == (lang == "zh")


def test_every_grid_point_was_scored_on_dev_only():
    from experiments.asr.kaldi_compare import GRID, SYSTEMS

    grid = read("kaldi-grid")
    keys = {
        (r["lang"], r["lm"], float(r["lmwt"]), float(r["wip"]), float(r["temperature"]))
        for r in grid
    }
    assert len(keys) == len(grid)
    assert keys == {
        (lang, lm, *point)
        for lang, lms in SYSTEMS.items()
        for lm in (*lms, "direct")
        for point in GRID
    }
    assert all(int(r["reference"]) == {"zh": 188, "en": 501}[r["lang"]] for r in grid)


def test_new_audio_confirmed_with_isolated_adaptation():
    rows = read("kaldi-check")
    assert len(keyed(rows)) == 80
    for part in ("dev", "holdout", "fresh"):
        assert keyed(rows).keys().isdisjoint(keyed(read(f"kaldi-{part}")))
    for lang, key, expected in [
        ("zh", "direct_vote", (590, 190, 171)),
        ("en", "large_fused", (867, 278, 198)),
    ]:
        selected = [r for r in rows if r["lang"] == lang]
        assert len(selected) == 40
        assert (
            tuple(sum(int(row[col]) for row in selected) for col in ("reference", "sat", key))
            == expected
        )
