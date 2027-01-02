"""Recompute the compact report from the archived official counts."""

import json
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


def test_mandarin_per_wav_control():
    report = _report("v5", "zh", "perwav", 100_000_000)
    assert report["package_bytes"] == 99_909_910
    assert report["package_sha256"] == _report("v5", "en", "perwav", 100_000_000)["package_sha256"]
    _check(report["all"], (7176, 104765, 11814, 11.2767, 11.3566, 2986))
    _check(report["new"], (6786, 99050, 11140, 11.2468, 11.3323, 2828))


def test_stronger_english_control_under_both_feature_protocols():
    batch = _report("curve100", "en", "official", 100_000_000)
    wav = _report("curve100", "en", "perwav", 100_000_000)
    for report in (batch, wav):
        assert report["package_bytes"] == 98_174_801
        assert (
            report["package_sha256"]
            == "99f1b978ca79ec9bfa4b01122c67a8bf49c2c65e2c17fa6db5a7840ade9fbe97"
        )
    _check(batch["all"], (2620, 52576, 4464, 8.4906, 9.6355, 969))
    _check(batch["new"], (2230, 44501, 3757, 8.4425, 9.5221, 826))
    _check(wav["all"], (2620, 52576, 4471, 8.5039, 9.6860, 967))
    _check(wav["new"], (2230, 44501, 3758, 8.4448, 9.5630, 825))
    assert list(batch["all"]["speakers_better_tied_worse"]) == [30, 1, 9]
    assert list(wav["all"]["speakers_better_tied_worse"]) == [32, 0, 8]


def _native_936(lang):
    report = _report("9.36MB", lang, "perwav", 10_000_000)
    profile = json.loads((ROOT / "9.36MB/size.json").read_text())
    package, cache = profile["distribution"], profile["cache"]
    assert report["features"] == "per-wav"
    assert package["speech_tools"] == "bundled"
    assert (
        report["package_sha256"]
        == package["sha256"]
        == "7ef249f9485a0b16b91b63bf5ff2740ec14f85dcab776d504cf39b95c7cbab50"
    )
    assert (
        report["cache_sha256"]
        == cache["sha256"]
        == "ea61c8e0826106f18e65029a2bcebcef382817cef609a2fc82b1d6c60ff608eb"
    )
    assert (
        report["package_bytes"] == package["bytes"] == sum(package["by_kind"].values()) == 9_362_913
    )
    assert report["cache_bytes"] == cache["bytes"] == sum(cache["by_kind"].values()) == 888_501_223
    assert package["bytes"] + cache["bytes"] == profile["package_plus_cache_bytes"]
    return report


def test_native_936_mandarin_per_wav():
    report = _native_936("zh")
    _check(report["all"], (7176, 104765, 13210, 12.6092, 12.7027, 2711))
    _check(report["new"], (6786, 99050, 12494, 12.6138, 12.7137, 2555))
    assert report["all"]["before"] == 11814
    assert report["all"]["speakers_better_tied_worse"] == (0, 0, 20)


def test_native_936_english_per_wav():
    report = _native_936("en")
    _check(report["all"], (2620, 52576, 5333, 10.1434, 11.3137, 816))
    _check(report["new"], (2230, 44501, 4480, 10.0672, 11.2192, 691))
    assert report["all"]["before"] == 4793
    assert report["all"]["speakers_better_tied_worse"] == (7, 0, 33)
