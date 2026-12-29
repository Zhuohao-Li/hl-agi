import csv
from pathlib import Path

import pytest

from experiments.breakout.verify import verify
from hl.benchmark import save
from hl.breakout import article_starts
from hl.core import Episode


def episodes(score):
    return [
        Episode(start, score, 5000, True, False, start.noops + 20_000 - start.noops % 4)
        for start in article_starts()
    ]


def test_perfect_single_and_multi_policy_cli_reports(tmp_path):
    path = tmp_path / "result.csv"
    results = {"local": episodes(864.0)}
    save(path, "breakout", "article", results)
    assert "31/31 at 864" in verify(path, "local")
    results.update(baseline=episodes(100), reference=episodes(864))
    save(path, "breakout", "article", results)
    assert "frames=20000..20028" in verify(path, "local")
    with pytest.raises(ValueError, match="expected 864"):
        verify(path, "baseline")
    with pytest.raises(ValueError, match="reference"):
        verify(path, "reference")
    with pytest.raises(ValueError, match="Missing policy"):
        verify(path, "absent")


@pytest.mark.parametrize("fault", ["missing", "duplicate", "reordered", "extra"])
def test_incomplete_or_repeated_openings(tmp_path, fault):
    path = tmp_path / "result.csv"
    runs = episodes(864)
    if fault == "missing":
        runs.pop()
    elif fault == "duplicate":
        runs[4] = runs[3]
    elif fault == "reordered":
        runs[3], runs[4] = runs[4], runs[3]
    else:
        runs.append(runs[0])
    save(path, "breakout", "article", {"local": runs})
    with pytest.raises(ValueError, match="opening"):
        verify(path, "local")


@pytest.mark.parametrize(
    "change",
    [
        {"seed": "1"},
        {"noops": "1"},
        {"task": "pendulum"},
        {"split": "dev"},
        {"score": "NaN"},
        {"score": "863.9999999999999999"},
        {"score": "865"},
        {"steps": "0"},
        {"frames": "19996"},
        {"frames": "20001"},
        {"steps": "27000", "frames": "108000"},
        {"steps": "27001", "frames": "108001"},
        {"terminated": "False"},
        {"truncated": "True"},
    ],
)
def test_rejects_invalid_episode_with_line_number(tmp_path, change):
    path = tmp_path / "result.csv"
    save(path, "breakout", "article", {"local": episodes(864)})
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    rows[0].update(change)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match="line 2"):
        verify(path, "local")


def test_published_planner_results_cover_all_article_openings():
    path = Path(__file__).resolve().parents[1] / "experiments/breakout/article.csv"
    assert "31/31 at 864" in verify(path, "planner")
