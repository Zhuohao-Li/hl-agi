import numpy as np
import pytest

from hl.chase import LEFT, RIGHT
from hl.edge import Edge
from hl.precision import Precision


@pytest.mark.parametrize("mirror, expected", [(False, RIGHT), (True, LEFT)])
def test_inward_rebound_before_last_decision(mirror, expected):
    # One interval includes both leftward and rightward travel. A straight
    # extrapolation of the observed displacement would leave the paddle parked.
    obs = np.zeros((4, 84, 84), dtype=np.uint8)
    obs[:, 76, 5:12] = 110
    obs[-2, 63, 5] = obs[-1, 68, 6] = 110
    if mirror:
        obs = obs[:, :, ::-1]
    assert Edge()(obs, 4) == expected
    assert Precision()(obs, 4) != expected


def test_urgent_countersteer_cannot_be_cancelled_by_stall_offset():
    policy = Edge()
    policy.direction = 1
    assert policy.offset(200, 1.0) == 0
    assert policy.offset(200, 2.0) == 3
    policy.direction = 0
    assert policy.offset(200, 1.0) == 3
