import csv

import pytest

from hl.trace import record


@pytest.mark.parametrize(
    ("task", "policy"), [("breakout", "chase"), ("reacher", "reach"), ("pendulum", "tilt")]
)
def test_feedback_round_trip(tmp_path, task, policy):
    path = tmp_path / "trace.csv"
    run = record(task, policy, 0, path)
    with path.open() as stream:
        steps = list(csv.DictReader(stream))
    assert len(steps) == run.steps
    assert all(int(row["step"]) == i and None not in row for i, row in enumerate(steps))
    assert sum(float(row["reward"]) for row in steps) == pytest.approx(run.score)
    if task == "breakout":
        assert steps[0]["ball_x"] == ""
        assert steps[0]["action"] == "1"
        assert int(steps[0]["lives_after"]) > int(steps[-1]["lives_after"])
