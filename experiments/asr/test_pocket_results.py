import csv
from pathlib import Path


def test_identical_portable_test_clips_and_counts():
    def rows(name):
        with Path(__file__).with_name(name).open() as stream:
            return list(csv.DictReader(stream))

    scored = rows("pocket-test.csv")
    assert len(scored) == 200
    for a, b in zip(scored, rows("holdout.csv"), strict=True):
        assert all(a[k] == b[k] for k in ("lang", "id", "reference"))
    for lang, expected in [("zh", (1438, 851, 775)), ("en", (2161, 1548, 1302))]:
        assert (
            tuple(
                sum(int(r[k]) for r in scored if r["lang"] == lang)
                for k in ("reference", "small", "wide")
            )
            == expected
        )
