import numpy as np
import pytest

from hl.core import Start, evaluate
from hl.reacher import Reach, Steer, article_starts, make_env


def test_reacher_starts_have_no_wait():
    starts = article_starts()
    assert starts == tuple(Start(60_040_000 + i) for i in range(256))
    with pytest.raises(ValueError, match="wait"):
        make_env(Start(0, 1))


def test_reach_torques_point_towards_target():
    # Both links extend in +x. The target is above the fingertip.
    obs = np.array([1, 1, 0, 0, 0.21, 0.1, 0, 0, 0, -0.1])
    action = Reach()(obs, 0)
    assert action.dtype == np.float32
    assert 0 < action[1] < action[0] <= 1
    obs[6:8] = (100, -100)
    np.testing.assert_array_equal(Reach()(obs, 1), [-1, 1])


def test_reach_completes_a_development_episode():
    run = evaluate(make_env, Reach, Start(0))
    assert run.steps == 50 and run.truncated
    assert np.isfinite(run.score)


def test_steer_reaches_inner_workspace_without_stalling():
    trajectory = []
    run = evaluate(make_env, Steer, Start(4), trajectory.append)
    assert run.score > -4
    assert np.linalg.norm(trajectory[-1].observation[8:10]) < 0.001


@pytest.mark.parametrize("x", [0.0, 0.21, -0.19])
def test_steer_handles_collinear_targets_and_elbow_limit(x):
    obs = np.array([1, 1, 0, 0, x, 0, 0, 0, 0.21 - x, 0])
    action = Steer()(obs, 0)
    assert action.dtype == np.float32
    assert np.all(np.abs(action) <= 1)
    if x == 0.21:
        np.testing.assert_allclose(action, [0.0, 0.0], atol=1e-6)
    else:
        assert np.linalg.norm(action) > 0


def test_steer_beats_reach_on_each_development_start():
    for seed in range(8):
        baseline = evaluate(make_env, Reach, Start(seed))
        improved = evaluate(make_env, Steer, Start(seed))
        assert improved.score > baseline.score
