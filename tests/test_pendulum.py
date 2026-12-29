import numpy as np
import pytest

from hl import pendulum
from hl.core import Start, evaluate


def test_seed_range_and_control_saturation():
    starts = pendulum.article_starts()
    assert len(set(starts)) == 256
    assert starts[0] == Start(60_040_000)
    assert starts[-1] == Start(60_040_255)
    for lean in (-1.0, 1.0):
        action = pendulum.Tilt()(np.array([0, lean, 0, 0]), 0)
        assert action.dtype == np.float32
        assert action.tolist() == [3 * lean]


def test_tilt_eventually_fails_from_cart_drift():
    history = []
    episode = evaluate(pendulum.make_env, pendulum.Tilt, Start(0), history.append)
    assert episode.terminated
    assert 100 < episode.steps < 400
    assert max(abs(t.observation[0]) for t in history) > 0.95


def test_balance_stays_near_center_for_the_full_horizon():
    history = []
    result = evaluate(pendulum.make_env, pendulum.Balance, Start(0), history.append)
    assert result.score == 1000 and result.truncated and not result.terminated
    assert max(abs(t.observation[0]) for t in history) < 0.05


def test_rejects_an_atari_opening_wait():
    with pytest.raises(ValueError, match="wait"):
        pendulum.make_env(Start(0, 4))
