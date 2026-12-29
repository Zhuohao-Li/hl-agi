from unittest.mock import call, patch

import numpy as np
import pytest

from hl import breakout
from hl.core import Start


def test_article_starts():
    starts = breakout.article_starts()
    assert [start.noops for start in starts] == list(range(31))
    assert [start.seed for start in starts] == list(range(743_519, 744_810, 43))


def test_public_actions_and_stacked_observations():
    start = breakout.article_starts()[3]
    with (
        breakout.make_env(start) as env,
        patch.object(env.unwrapped, "step", wraps=env.unwrapped.step) as step,
    ):
        obs, info = env.reset(seed=start.seed)
        assert info["opening_reward"] == 0
        assert info["episode_frame_number"] == 3
        assert step.call_args_list == [call(0)] * 3
        assert obs.shape == (4, 84, 84)
        assert obs.dtype == np.uint8
        np.testing.assert_array_equal(obs[0], obs[-1])
        assert env.action_space.n == 4
        for action, button in enumerate((0, 1, 3, 4)):
            step.reset_mock()
            frames, _, ended, capped, info = env.step(np.int32(action))
            assert not ended and not capped
            assert step.call_args_list == [call(button)] * 4
            np.testing.assert_array_equal(frames[:-1], obs[1:])
            obs = frames
        with pytest.raises(ValueError, match="Invalid Breakout action"):
            env.step(-1)


def test_opening_reward_is_counted_once_per_reset():
    with breakout.make_env(Start(seed=5, noops=2)) as env:
        raw_step = env.unwrapped.step

        def scoring_step(action):
            obs, _, terminated, truncated, info = raw_step(action)
            return obs, 1.0, terminated, truncated, info

        with patch.object(env.unwrapped, "step", scoring_step):
            for _ in range(2):
                _, info = env.reset()
                assert info["opening_reward"] == 2
                assert env.step(0)[1] == 4


def test_frame_limit_includes_wait_and_can_interrupt_an_action(monkeypatch):
    assert breakout.FRAME_LIMIT == 108_000
    monkeypatch.setattr(breakout, "FRAME_LIMIT", 8)
    with breakout.make_env(Start(seed=42, noops=3)) as env:
        env.reset()
        assert not env.step(0)[3]  # 3 opening frames + 4 frames of NOOP
        _, _, terminated, truncated, info = env.step(0)
        assert truncated and not terminated
        assert info["episode_frame_number"] == 8


def test_reference_uses_public_button_order():
    pytest.importorskip("envpool")
    policy = breakout.reference()
    with breakout.make_env(Start(4)) as env:
        obs, _ = env.reset()
        assert env.action_space.contains(policy(obs, 0))
