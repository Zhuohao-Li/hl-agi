import numpy as np
import pytest

from hl.chase import FIRE, NOOP, RIGHT, Chase
from hl.landing import Landing, intercept, reflect


def stack(paddle, positions=()):
    obs = np.zeros((4, 84, 84), dtype=np.uint8)
    obs[:, 76, paddle - 4 : paddle + 5] = 110
    for i, (x, y) in enumerate(positions, start=4 - len(positions)):
        obs[i, y, x] = 110
    return obs


@pytest.mark.parametrize("x, expected", [(-5, 12), (35, 35), (86, 73), (160, 8)])
def test_reflection_at_both_walls(x, expected):
    assert reflect(x) == expected


def test_anticipates_left_wall_rebound_that_chase_missed():
    # Rounded samples from the first loss on development opening 0.
    obs = stack(8, [(17, 57), (13, 60), (9, 63), (5, 66)])
    assert Chase()(obs, 437) == NOOP
    assert Landing()(obs, 437) == RIGHT


def test_no_extrapolation_across_a_reversal_or_gap():
    obs = stack(42, [(12, 54), (8, 57), (4, 60), (8, 63)])
    x, _ = intercept(obs, (8, 63))
    assert x == pytest.approx(8 + 4 * (74.8 - 63) / 3)
    assert intercept(stack(42, [(4, 60)]), (4, 60)) is None
    assert intercept(stack(42, [(4, 60), (8, 57)]), (8, 57)) is None


def test_credits_movement_pending_after_a_command():
    strategy = Landing()
    assert strategy(stack(42), 0) == FIRE
    assert strategy(stack(33, [(47, 55), (47, 58)]), 200) == RIGHT
    obs = stack(38, [(47, 58), (47, 61)])
    assert Landing()(obs, 201) == RIGHT
    assert strategy(obs, 201) == NOOP
