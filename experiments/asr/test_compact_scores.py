"""Recompute the compact report from the archived official counts."""

from pathlib import Path

from experiments.asr.small_tradeoff import compare

ROOT = Path(__file__).with_name("compact-scores")


def _report(name, lang, mode, budget):
    label = f"{mode}-{lang}"
    root = ROOT / name
    return compare(
        lang,
        root / f"{label}.csv.gz",
        root / f"{label}-hist.csv.gz",
        against=ROOT / "v5" / f"{label}.csv.gz" if mode == "perwav" else None,
        budget=budget,
    )


def _check(row, expected):
    assert (
        row["recordings"],
        row["reference"],
        row["errors"],
        round(row["rate"] * 100, 4),
        round(row["mean_rate"] * 100, 4),
        row["exact"],
    ) == expected


def test_english_per_wav_control():
    report = _report("v5", "en", "perwav", 100_000_000)
    assert report["package_bytes"] == 99_909_910
    assert (
        report["package_sha256"]
        == "2ce96c0a93afb984ecdeac59884e1dd9a3cee9a87c2b0e872e228dc38338f21f"
    )
    _check(report["all"], (2620, 52576, 4793, 9.1163, 10.3018, 921))
    _check(report["new"], (2230, 44501, 4061, 9.1256, 10.2222, 772))
