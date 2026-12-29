import csv

import pytest

from hl.benchmark import TASKS, compare, openings, save, summarize
from hl.core import Episode, Start


@pytest.mark.parametrize("task", TASKS)
def test_development_and_reported_starts_are_disjoint(task):
    dev = openings(task, "dev")
    article = openings(task, "article")
    assert len(set(dev)) == 8
    assert {s.seed for s in dev}.isdisjoint(s.seed for s in article)


def test_paired_scoring_includes_ties_and_regressions(tmp_path):
    def runs(scores):
        return [Episode(Start(i), score, 1, True, False) for i, score in enumerate(scores)]

    results = {"A": runs([1, 2, 4]), "B": runs([5, 2, 3])}
    assert "delta=+1.0000 W/T/L=1/1/1" in summarize(results)[1]
    output = tmp_path / "logs" / "example.csv"
    save(output, "demo", "dev", results)
    with output.open() as stream:
        records = list(csv.DictReader(stream))
    assert len(records) == 6
    assert records[-1]["seed"] == "2"
    assert records[-1]["policy"] == "B"
    results["B"].reverse()
    with pytest.raises(ValueError, match="paired"):
        summarize(results)


def test_parallel_evaluation_preserves_start_order():
    starts = (Start(5), Start(2))
    results = compare("pendulum", ["tilt", "balance"], starts, 2)
    for runs in results.values():
        assert tuple(r.start for r in runs) == starts
    assert "W/T/L=2/0/0" in summarize(results)[1]
