import csv
from pathlib import Path

import pytest

from experiments.asr import kaldi_ablation as trial


def test_reject_test_batches(tmp_path):
    for split in ("official", "blind", "check", "holdout", "fresh"):
        with pytest.raises(ValueError, match="Development"):
            trial.candidates(tmp_path, "en", split)


@pytest.mark.parametrize(
    "lang,expected",
    [
        ("en", {"full18": 490, "full18_mix": 446, "fourgram18": 404, "fourgram18_mix": 376}),
        ("zh", {"scaled": 336, "gate": 318, "fourgram": 282}),
    ],
)
def test_same_confirmation_recordings_and_references(lang, expected):
    def load(name):
        with Path(__file__).with_name(name).open() as file:
            return [r for r in csv.DictReader(file) if r["lang"] == lang]

    rows = load(f"kaldi-tree-{lang}-confirm.csv")
    assert len(rows) == 120
    columns = ("id", "split", "reference")

    def identities(data):
        return {tuple(r[k] for k in columns) for r in data}

    assert identities(rows) == identities(load("kaldi-scale-confirm.csv"))
    for k, total in expected.items():
        assert sum(int(row[k]) for row in rows) == total
