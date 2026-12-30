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
