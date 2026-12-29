import csv
from pathlib import Path

from experiments.asr.score_classic import FIELDS


def read(name):
    with Path(__file__).with_name(name + ".csv").open() as stream:
        return list(csv.DictReader(stream))


def test_same_inputs_and_baseline_on_every_row():
    for split in ("dev", "holdout", "fresh"):
        rows = read("classic-" + split)
        assert tuple(rows[0]) == FIELDS
        assert len(rows) == (24 if split == "dev" else 200)
        for old, new in zip(read("dictation-" + split), rows, strict=True):
            assert all(old[k] == new[k] for k in ("lang", "id", "reference"))
            assert old["frozen"] == new["dictate"]
            for k in FIELDS[3:]:
                if (
                    k in ("official", "compact", "compact_reduced", "medium", "second_official")
                    and new["lang"] == "zh"
                ):
                    assert new[k] == ""
                else:
                    assert int(new[k]) >= 0
    for prev, row in zip(read("pocket-test"), read("classic-holdout"), strict=True):
        assert (prev["id"], prev["wide"]) == (row["id"], row["pocket"])


def test_error_counts_including_regressions():
    for split, lang, expected in (
        ("holdout", "zh", (1438, 775, 765, 663, 706, 666)),
        ("fresh", "zh", (1470, 843, 839, 749, 756, 745)),
        ("holdout", "en", (2161, 1302, 1257, 1261, 1272, 1135, 1250, 1271, 1208, 1214, 1092)),
        ("fresh", "en", (1925, 1168, 1151, 1106, 1170, 1059, 1095, 1142, 1097, 1085, 1055)),
    ):
        rows = [r for r in read("classic-" + split) if r["lang"] == lang]
        assert len(rows) == 100
        assert (
            tuple(sum(int(r[k]) for r in rows) for k in FIELDS[2:] if rows[0][k] != "") == expected
        )
