import pytest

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
    ],
)
def test_development_replay(variant, lang, n, previous, isolated, offline):
    import csv
    from pathlib import Path

    from experiments.asr.kaldi_impact import impact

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
