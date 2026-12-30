import csv
from collections import Counter
from pathlib import Path

import pytest

from experiments.asr.kaldi_impact import impact
from experiments.asr.small_paired import compare


def test_pair_by_speaker_partition_and_check_protocol(tmp_path):
    header = "lang,sample,speaker,clips,reference,recognized,final"
    old = tmp_path / "small-official-en.csv"
    old.write_text(header + "\nen,new,7,2,5,5,2\nen,blind,7,1,4,3,1\n")
    single = tmp_path / "single.csv"
    single.write_text(header + "\nen,blind,7,1,4,4,0\nen,new,7,2,5,4,1\n")
    pooled = tmp_path / "pooled.csv"
    data = (
        header + ",protocol\nen,new,7,2,5,5,0,offline-speaker\nen,blind,7,1,4,4,1,offline-speaker\n"
    )
    pooled.write_text(data)
    rows = compare("en", "official", single, pooled, directory=tmp_path)
    assert [(r["previous"], r["isolated"], r["offline"]) for r in rows] == [(2, 1, 0), (1, 0, 1)]
    with pytest.raises(ValueError, match="protocol"):
        compare("en", "official", pooled, single, directory=tmp_path)
    for bad, problem in (
        (data.replace("new,7,2", "new,7,3"), "Unequal"),
        (data.replace("new,7", "new,8"), "Unmatched"),
        (data.replace("5,5,0", "5,4,0"), "Impossible"),
        (data.replace("blind", "new"), "repeated"),
    ):
        pooled.write_text(bad)
        with pytest.raises(ValueError, match=problem):
            compare("en", "official", single, pooled, directory=tmp_path)


@pytest.mark.parametrize(
    "variant,lang,n,previous,isolated,offline",
    [
        ("adapted", "en", 2564, 313, 273, 250),
        ("adapted", "zh", 1735, 227, 195, 198),
        ("expanded", "en", 2564, 313, 253, 234),
        ("mmi4", "en", 2564, 313, 232, 217),
        ("mmi8", "en", 2564, 313, 244, 224),
        ("mmi12", "en", 2564, 313, 277, 264),
        ("mmi4", "zh", 1735, 227, 174, 181),
        ("mmi4-refined", "zh", 1735, 227, 166, 181),
        ("context", "en", 2564, 313, 222, 215),
    ],
)
def test_development_replay(variant, lang, n, previous, isolated, offline):
    directory = Path(__file__).parent
    with (directory / f"{variant}-confirm-{lang}.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    with (directory / f"small-confirm-{lang}.csv").open() as stream:
        baseline = {row["id"]: row for row in csv.DictReader(stream)}
    assert len(rows) == len(baseline) == 120
    for row in rows:
        old = baseline.pop(row["id"])
        assert (row["lang"], row["split"]) == (lang, "confirm")
        assert row["reference"] == old["reference"]
        assert row["previous"] == old["final"]
        for mode in ("isolated", "offline"):
            assert abs(int(row["reference"]) - int(row[f"{mode}_length"])) <= int(row[mode])
    for mode, count in (("isolated", isolated), ("offline", offline)):
        assert impact(rows, lang, "previous", mode)[:3] == (n, previous, count)


@pytest.mark.parametrize(
    "variant,lang,clips,n,previous,isolated,offline,speakers,new",
    [
        ("adapted", "en", 2620, 52576, 6601, 5452, 5357, (40, 0, 0), (2230, 44501, 4597, 4547)),
        (
            "adapted",
            "zh",
            7176,
            104765,
            17098,
            13123,
            12026,
            (20, 0, 0),
            (6786, 99050, 12382, 11347),
        ),
        ("mmi", "en", 2620, 52576, 6601, 4934, 4839, (40, 0, 0), (2230, 44501, 4189, 4092)),
        ("mmi", "zh", 7176, 104765, 17098, 11814, 10918, (20, 0, 0), (6786, 99050, 11137, 10313)),
        ("context", "en", 2620, 52576, 6601, 4804, 4716, (40, 0, 0), (2230, 44501, 4068, 3992)),
    ],
)
def test_full_adapted_results(variant, lang, clips, n, previous, isolated, offline, speakers, new):
    directory = Path(__file__).parent
    with (directory / f"{variant}-official-{lang}.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    with (directory / f"small-official-{lang}.csv").open() as stream:
        baseline = {(r["sample"], r["speaker"]): r for r in csv.DictReader(stream)}
    assert sum(int(r["clips"]) for r in rows) == clips
    for row in rows:
        old = baseline.pop((row["sample"], row["speaker"]))
        assert row["lang"] == old["lang"] == lang
        assert row["reference"] == old["reference"] and row["clips"] == old["clips"]
        assert row["previous"] == old["final"]
        for mode in ("isolated", "offline"):
            assert abs(int(row["reference"]) - int(row[f"{mode}_length"])) <= int(row[mode])
    assert not baseline
    assert impact(rows, lang, "previous", "isolated", grouped=True)[:4] == (
        n,
        previous,
        isolated,
        speakers,
    )
    assert impact(rows, lang, "previous", "offline", grouped=True)[:3] == (n, previous, offline)
    assert (
        tuple(
            sum(int(r[k]) for r in rows if r["sample"] == "new")
            for k in ("clips", "reference", "isolated", "offline")
        )
        == new
    )


@pytest.mark.parametrize(
    "before,after,lang,n,solo,batch",
    [
        ("base-vocab", "adapted", "en", 52576, (5819, 5452, (33, 2, 5)), (5721, 5357, (33, 3, 4))),
        ("adapted", "mmi", "en", 52576, (5452, 4934, (38, 1, 1)), (5357, 4839, (38, 0, 2))),
        ("adapted", "mmi", "zh", 104765, (13123, 11814, (20, 0, 0)), (12026, 10918, (20, 0, 0))),
        ("mmi", "context", "en", 52576, (4934, 4804, (33, 1, 6)), (4839, 4716, (29, 4, 7))),
    ],
)
def test_successive_versions_keep_every_partition(before, after, lang, n, solo, batch):
    directory = Path(__file__).parent
    with (directory / f"{before}-official-{lang}.csv").open() as stream:
        base = list(csv.DictReader(stream))
    with (directory / f"{after}-official-{lang}.csv").open() as stream:
        expanded = list(csv.DictReader(stream))
    fields = ("lang", "sample", "speaker", "clips", "reference", "previous")
    for old, new in zip(base, expanded, strict=True):
        assert all(old[k] == new[k] for k in fields)
        for mode in ("isolated", "offline"):
            new["base_" + mode] = old[mode]
    assert impact(expanded, lang, "base_isolated", "isolated", grouped=True)[:4] == (n, *solo)
    assert impact(expanded, lang, "base_offline", "offline", grouped=True)[:4] == (n, *batch)


def test_mandarin_refinement_keeps_both_development_samples_separate():
    directory = Path(__file__).parent
    with (directory / "refine-zh.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len({r["id"] for r in rows}) == len(rows) == 156
    for row in rows:
        assert row["lang"] == "zh"
        for mode in ("isolated", "refined"):
            assert abs(int(row["reference"]) - int(row[f"{mode}_length"])) <= int(row[mode])
    valid = [r for r in rows if r["split"] == "validation"]
    confirm = [r for r in rows if r["split"] == "confirm"]
    assert (len(valid), len(confirm)) == (36, 120)
    assert impact(valid, "zh", "isolated", "refined")[:4] == (553, 47, 40, (6, 30, 0))
    assert impact(confirm, "zh", "isolated", "refined")[:4] == (1735, 195, 190, (6, 32, 2))
    with (directory / "adapted-confirm-zh.csv").open() as stream:
        for original, replay in zip(csv.DictReader(stream), confirm, strict=True):
            for key in ("id", "reference", "isolated", "isolated_length"):
                assert original[key] == replay[key]


def test_short_word_rule_did_not_transfer_to_fresh_readings():
    directory = Path(__file__).parent
    with (directory / "short-words-en.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    ids = {r["id"] for r in rows}
    assert len(ids) == len(rows) == 240
    assert list(Counter(s.split("-")[0] for s in ids).values()) == [6] * 40
    for filename in ("mmi4-confirm-en.csv", "kaldi-scale-validation.csv"):
        with (directory / filename).open() as stream:
            assert ids.isdisjoint(r["id"] for r in csv.DictReader(stream))
    assert sum(int(r["changed"]) for r in rows) == 39
    assert all(r["changed"] == "1" or r["original"] == r["short_words"] for r in rows)
    assert impact(rows, "en", "original", "short_words")[:4] == (5407, 503, 504, (8, 25, 7))


def test_mmi_updates_on_second_development_sample():
    directory = Path(__file__).parent
    with (directory / "mmi-validation-en.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    with (directory / "kaldi-scale-validation.csv").open() as stream:
        refs = {r["id"]: r["reference"] for r in csv.DictReader(stream) if r["lang"] == "en"}
    assert len(refs) == len(rows) == 36
    assert {r["id"]: r["reference"] for r in rows} == refs
    for trial, errors in (("mmi4", 50), ("mmi8", 59), ("mmi12", 64)):
        assert impact(rows, "en", "original", trial)[:3] == (697, 56, errors)


def test_mandarin_refinement_with_mmi_only_changes_isolated_results():
    directory = Path(__file__).parent
    with (directory / "mmi-validation-zh.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 36
    assert impact(rows, "zh", "original", "mmi4")[:3] == (553, 47, 38)
    assert impact(rows, "zh", "refined", "mmi4_refined")[:3] == (553, 40, 36)
    with (directory / "mmi4-confirm-zh.csv").open() as stream:
        before = list(csv.DictReader(stream))
    with (directory / "mmi4-refined-confirm-zh.csv").open() as stream:
        for a, b in zip(before, csv.DictReader(stream), strict=True):
            for key in ("id", "reference", "offline", "offline_length"):
                assert a[key] == b[key]


def test_word_context_on_disjoint_readings_from_the_same_40_readers():
    directory = Path(__file__).parent
    with (directory / "context-development-en.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    ids = {r["id"] for r in rows}
    assert len(ids) == len(rows) == 480
    for filename in ("context-confirm-en.csv", "mmi-validation-en.csv"):
        with (directory / filename).open() as stream:
            assert ids.isdisjoint(r["id"] for r in csv.DictReader(stream))
    with (directory / "short-words-en.csv").open() as stream:
        arbiter = {r["id"]: r["original"] for r in csv.DictReader(stream)}
    assert {r["id"]: r["original"] for r in rows if r["sample"] == "arbiter"} == arbiter
    for name, expected in (
        ("arbiter", (5407, 503, 492, (11, 27, 2))),
        ("reserve", (4603, 443, 439, (8, 29, 3))),
    ):
        subset = [r for r in rows if r["sample"] == name]
        assert list(Counter(r["id"].split("-")[0] for r in subset).values()) == [6] * 40
        assert impact(subset, "en", "original", "context")[:4] == expected
    assert impact(rows, "en", "original", "context")[:4] == (10010, 946, 931, (17, 19, 4))
