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


@pytest.mark.parametrize(
    "system,lang,counts",
    [
        (
            "wide",
            "en",
            {
                "full18": 466,
                "full18_mix": 436,
                "fourgram18": 381,
                "fourgram18_mix": 340,
                "single": 366,
            },
        ),
        (
            "deep",
            "en",
            {
                "full18": 375,
                "full18_mix": 373,
                "fourgram18": 280,
                "fourgram18_mix": 300,
                "single": 280,
            },
        ),
        ("wide", "zh", {"scaled": 349, "gate": 362, "fourgram": 302, "blend": 267}),
        ("corpus", "zh", {"scaled": 332, "gate": 323, "fourgram": 274, "blend": 248}),
        ("context", "zh", {"scaled": 290, "gate": 281, "fourgram": 235, "blend": 228}),
    ],
)
def test_wider_models_have_exactly_the_same_utterances(system, lang, counts):
    def read(name):
        with Path(__file__).with_name(f"kaldi-{name}-{lang}-confirm.csv").open() as f:
            return list(csv.DictReader(f))

    tree, rows = read("tree"), read(system)
    assert len(rows) == len(tree)
    for x, y in zip(tree, rows, strict=True):
        for key in ("id", "reference", "lang", "split"):
            assert x[key] == y[key]
    for column, expected in counts.items():
        assert sum(int(r[column]) for r in rows) == expected
