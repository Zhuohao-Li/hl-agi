import numpy as np
import pytest

from hl.chase import NOOP, RIGHT
from hl.planner import Planner, aim_offset, fast_intercept, plan


def test_intercept_detects_a_bounce_during_the_observation_gap():
    # A small displacement at the wall hides a reversal. Four raw frames
    # remain, enough for eight horizontal pixels at full speed.
    assert fast_intercept((10, 174.5), (13, 161)) == (18, 4)
    assert fast_intercept((150, 174.5), (147, 161)) == (142, 4)
    # The next bounce can also be between the current sample and contact.
    assert fast_intercept((147, 174.5), (139, 161)) == (147, 4)


@pytest.mark.parametrize(
    "budget,target,expected",
    [
        (-0.1, 80, (0, False)),  # a new command cannot arrive in time
        (2, 67, (1, True)),  # only half a stride is available
        (2, 56, (0, True)),
        (6, 67, (0, False)),  # wait a turn, then use the half stride
        (6, 90, (1, False)),  # one whole stride followed by half a stride
        (6, 22, (-1, False)),
    ],
)
def test_reachable_contacts(budget, target, expected):
    assert plan(2, 12, target, budget) == expected


def test_moving_paddle_trail_does_not_widen_the_contact_area():
    obs = np.zeros((4, 84, 84), dtype=np.uint8)
    obs[:, 76, 27:35] = 110
    policy = Planner()
    policy.width = 12
    policy.direction = 1
    policy(obs, 1)
    assert policy.width == 12
    policy.direction = 0
    policy(obs, 2)
    assert policy.width == 16


def test_last_command_is_not_reversed_while_ball_keeps_descending():
    obs = np.zeros((4, 84, 84), dtype=np.uint8)
    policy = Planner()
    policy.position = 2
    policy.previous = (55, 158)
    obs[-1, 68, 33] = 110
    assert policy(obs, 10) == RIGHT
    assert policy.locked
    obs[-1, 68, 33] = 0
    obs[-1, 73, 37] = 110
    assert policy(obs, 11) == NOOP
    obs[-1, 73, 37] = 0
    obs[-1, 70, 40] = 110
    policy(obs, 12)
    assert not policy.locked


def test_long_stalls_widen_aim_then_progress_resets_it():
    # In development opening 0, even six pixels repeated the same flight
    # every 23 decisions. A broader contact broke the cycle.
    assert aim_offset(200, 200) == 0
    assert abs(aim_offset(1000, 1000)) == 6
    assert abs(aim_offset(1200, 1200)) == 7.5
    assert aim_offset(1247, 1247) == -aim_offset(1200, 1200)
    obs = np.zeros((4, 84, 84), dtype=np.uint8)
    obs[-1, 30:34, 10:50] = 110
    policy = Planner()
    policy(obs, 0)
    obs[-1, 30, 10:15] = 0
    policy(obs, 1200)
    assert policy.last_hit == 0
    obs[-1, 30, 15:20] = 0
    policy(obs, 1201)
    assert policy.last_hit == 1201
    assert aim_offset(1201, 1201 - policy.last_hit) == 0
