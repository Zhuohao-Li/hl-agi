import csv
from pathlib import Path

import numpy as np
import pytest

from experiments.mujoco.replay import SEEDS
from hl import pendulum


@pytest.fixture
def aligned():
    pytest.importorskip("envpool")
    from experiments.mujoco import aligned

    return aligned


def test_policy_state_belongs_to_one_slot_until_first_termination(aligned):
    players = []

    class CountCalls(pendulum.Tilt):
        def __init__(self):
            self.calls = 0
            players.append(self)

        def __call__(self, obs, step):
            assert self.calls == step
            self.calls += 1
            return super().__call__(obs, step)

    seeds = tuple(SEEDS[:4])
    local = aligned.Local("InvertedPendulum-v5", CountCalls)
    _, episodes = aligned.run_batch(local, seeds)
    assert len(players) == len(seeds)
    assert len({e.steps for e in episodes}) > 1
    assert [player.calls for player in players] == [e.steps for e in episodes]
    assert all(e.outcome == "terminated" for e in episodes)


def test_envpool_resets_are_paired_even_when_gym_resets_differ(aligned):
    seeds = tuple(reversed(SEEDS[:3]))
    for task in aligned.TASKS:
        rows = list(aligned.paired(*task, seeds))
        assert [row[1] for row in rows] == list(seeds)
        assert all(row[2] > 1e-5 for row in rows)
        published = task[0]().evaluate(seeds)
        assert [(row[-2], row[-1]) for row in rows] == [(e.score, e.steps) for e in published]


def test_mismatched_initial_observation_is_rejected(aligned, monkeypatch):
    original = aligned.run_batch

    def shifted(controller, seeds):
        starts, episodes = original(controller, seeds)
        if isinstance(controller, aligned.Local):
            starts[0, 0] += 0.01
        return starts, episodes

    monkeypatch.setattr(aligned, "run_batch", shifted)
    with pytest.raises(ValueError, match="Unpaired"):
        list(aligned.paired(*aligned.TASKS[1], SEEDS[:1]))


def test_committed_pairs_cover_all_seeds_and_match_reference_replay():
    directory = Path(__file__).parent
    with (directory / "summary.csv").open() as stream:
        references = {r["task"]: float(r["measured"]) for r in csv.DictReader(stream)}
    with (directory / "aligned.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 2 * len(SEEDS)
    for task in ("Reacher-v5", "InvertedPendulum-v5"):
        runs = [r for r in rows if r["task"] == task]
        assert [int(r["seed"]) for r in runs] == list(SEEDS)
        assert all(float(r["gym_initial_max_abs_diff"]) > 1e-5 for r in runs)
        mean = np.mean([float(r["reference_score"]) for r in runs])
        assert mean == pytest.approx(references[task], abs=5e-7)
