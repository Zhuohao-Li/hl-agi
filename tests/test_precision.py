import numpy as np

from hl.chase import FIRE, LEFT, NOOP
from hl.landing import Landing
from hl.precision import Precision


def test_corrects_before_the_final_decision_on_a_fast_descent():
    # Development opening 0, decisions 501–504. Landing waited until 505,
    # when the ball had already reached the edge of the paddle.
    obs = np.zeros((4, 84, 84), dtype=np.uint8)
    obs[:, 76, 38:47] = 110
    obs[:, 30, 20:40] = 110
    policy = Precision()
    assert policy(obs, 0) == FIRE
    obs[:, 76, 38:47] = 0
    obs[:, 76, 15:24] = 110
    obs[0, 61, 30] = obs[1, 64, 25] = obs[2, 67, 21] = 110
    obs[3, 71, 16:20] = obs[3, 70, 17] = 110
    obs[:, 30, 20:30] = 0  # recent brick removal
    assert Landing()(obs, 504) == NOOP
    assert policy(obs, 504) == LEFT


def test_only_perturbs_a_narrow_paddle_when_progress_stalls():
    obs = np.zeros((4, 84, 84), dtype=np.uint8)
    obs[:, 76, 39:46] = 110
    obs[:, 30, 20:40] = 110
    stalled, progressing = Precision(), Precision()
    for policy in (stalled, progressing):
        assert policy(obs, 0) == FIRE

    obs[-2, 70, 42] = obs[-1, 73, 42] = 110
    assert stalled(obs, 131) == LEFT
    obs[-1, 30, 20:30] = 0
    assert progressing(obs, 131) == NOOP
