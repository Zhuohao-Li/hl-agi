import numpy as np

from hl.narrow import Narrow


def approach(width):
    obs = np.zeros((4, 84, 84), dtype=np.uint8)
    obs[-1, 76, 38 : 38 + width] = 110
    obs[-2, 63, 36] = 110
    return obs


def test_one_decision_left_while_ball_moves_away_from_center():
    policy = Narrow()
    args = ((40, 69), 3.3, 1.07, 4.01, 74)
    assert policy.correct(approach(7), *args) == (3.3, 2.9)
    assert policy.correct(approach(9), *args) == (3.3, 3.5)
    assert policy.correct(approach(7), (40, 69), -3.3, 1.07, 4.01, 74) == (-3.3, 4.01)


def test_delay_aim_variation_on_narrow_fast_descents():
    policy = Narrow()
    args = ((40, 69), -2.5, 1.2, 4.5)
    assert policy.correct(approach(7), *args, 150)[0] == -2.5
    assert policy.correct(approach(9), *args, 150)[0] == -5.5
    assert policy.correct(approach(7), *args, 365)[0] == -5.5
