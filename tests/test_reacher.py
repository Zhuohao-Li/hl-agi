import numpy as np
import pytest

from hl.core import Start, evaluate
from hl.reacher import Reach, article_starts, make_env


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
