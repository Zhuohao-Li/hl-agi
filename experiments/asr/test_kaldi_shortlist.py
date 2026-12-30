import csv
from collections import Counter
from pathlib import Path

import pytest

from experiments.asr import kaldi_audit, kaldi_shortlist


def test_missing_hypotheses_fail_before_scoring(tmp_path, monkeypatch):
    monkeypatch.setattr(kaldi_shortlist.kaldi_scaled, "predict", lambda *args: {})
    with pytest.raises(ValueError, match="120 recordings"):
        list(kaldi_shortlist.evaluate(tmp_path, "en"))


@pytest.mark.parametrize(
    "lang,counts",
    [
        ("en", {"reference": 2564, "scaled": 489, "expanded": 481}),
        ("zh", {"reference": 1735, "scaled": 369, "gated": 352, "news": 350}),
    ],
)
def test_confirm_scores(lang, counts):
    with Path(__file__).with_name("kaldi-scale-confirm.csv").open() as f:
        rows = [row for row in csv.DictReader(f) if row["lang"] == lang]
    assert len(rows) == len({row["id"] for row in rows}) == 120
    assert {row["split"] for row in rows} == {"confirm"}
    speakers = Counter(kaldi_audit.identify(lang, row["id"])[1] for row in rows)
    assert len(speakers) == 40 and set(speakers.values()) == {3}
    for field, total in counts.items():
        values = [int(row[field]) for row in rows]
        assert min(values) >= 0 and sum(values) == total
