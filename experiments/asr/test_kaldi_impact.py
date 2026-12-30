import csv
from pathlib import Path

import pytest

from experiments.asr.kaldi_impact import impact


def test_repeated_speaker_and_different_lengths():
    rows = [
        {"lang": "en", "id": "1-2-1", "reference": 2, "a": 1, "b": 5},
        {"lang": "en", "id": "1-2-2", "reference": 8, "a": 5, "b": 0},
        {"lang": "en", "id": "2-1-1", "reference": 20, "a": 4, "b": 2},
    ]
    assert impact(rows[::-1], "en", "a", "b") == (30, 10, 7, (2, 0, 0), 10, 10)
    with pytest.raises(ValueError, match="two speakers"):
        impact(rows[:2], "en", "a", "b")
    with pytest.raises(ValueError, match="Repeated"):
        impact(rows * 2, "en", "a", "b")


def test_reported_two_batch_effects():
    rows = []
    for split in ("holdout", "fresh"):
        with Path(__file__).with_name(f"kaldi-scale-{split}.csv").open() as f:
            rows.extend(csv.DictReader(f))
    for lang, totals in [
        ("en", (4086, 937, 740, (37, 0, 3))),
        ("zh", (2908, 927, 816, (17, 1, 2))),
    ]:
        result = impact(rows, lang, "seed", "expanded_rule")
        assert result[:4] == totals
        assert result == impact(reversed(rows), lang, "seed", "expanded_rule")


def test_grouped_results_resample_whole_speakers_across_partitions():
    rows = [
        {"sample": "blind", "speaker": "1", "clips": 2, "reference": 8, "full": 2, "final": 3},
        {"sample": "new", "speaker": "1", "clips": 3, "reference": 12, "full": 3, "final": 0},
        {"sample": "new", "speaker": "2", "clips": 5, "reference": 10, "full": 2, "final": 1},
    ]
    rows = [dict(row, lang="en") for row in rows]
    result = impact(rows, "en", "full", "final", grouped=True)
    assert result == (30, 7, 4, (2, 0, 0), 10, 10)
    with pytest.raises(ValueError, match="Repeated"):
        impact(rows + rows, "en", "full", "final", grouped=True)
    with pytest.raises(ValueError, match="speaker summary"):
        impact([dict(rows[0], clips=0)], "en", "full", "final", grouped=True)
