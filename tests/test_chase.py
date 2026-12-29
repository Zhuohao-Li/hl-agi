import numpy as np
import pytest

from hl.chase import FIRE, LEFT, NOOP, RIGHT, Chase, detect_ball, detect_paddle


def empty_frame():
    frame = np.zeros((84, 84), dtype=np.uint8)
    frame[:, :4] = frame[:, 80:] = 142
    frame[:, [4, 79]] = 28
    frame[22:38] = 110  # bricks
    return frame


def test_exclude_walls_bricks_and_paddle_from_ball_detection():
    frame = empty_frame()
    assert detect_paddle(frame) is None
    frame[75:78, 40:48] = 110
    assert detect_paddle(frame) == 43.5
    assert detect_ball(frame) is None
    frame[73:75, 4:6] = 100
    assert detect_ball(frame) == (4.5, 73.5)


@pytest.mark.parametrize("x, action", [(None, FIRE), (20, LEFT), (44, NOOP), (70, RIGHT)])
def test_chase_uses_only_current_frame(x, action):
    obs = np.stack([empty_frame() for _ in range(4)])
    obs[:, 76, 40:48] = 110
    obs[:-1, 60, 20] = 100
    if x is not None:
        obs[-1, 60, x] = 100
    assert Chase()(obs, 7) == action
