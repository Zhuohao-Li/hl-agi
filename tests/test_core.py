import gymnasium as gym
import numpy as np
import pytest

from hl.core import Episode, Start, evaluate


class Counter(gym.Env):
    action_space = gym.spaces.Discrete(2)

    def __init__(self, start):
        self.start = start
        self.closed = False

    def reset(self, *, seed, options=None):
        assert seed == self.start.seed
        self.obs = np.array([0])
        return self.obs, {"opening_reward": 3.0}

    def step(self, action):
        assert action == self.obs[0]
        self.obs += 1  # Reuse a buffer, as some simulators do.
        return self.obs, 2, self.obs[0] == 2, False, {"lives": 1}

    def close(self):
        self.closed = True


class Memory:
    def __init__(self):
        self.calls = 0

    def __call__(self, obs, step):
        assert obs[0] == step == self.calls
        self.calls += 1
        return step


def test_episode_resets_history_counts_opening_and_retains_feedback():
    start = Start(3)
    for _ in range(2):
        history = []
        assert evaluate(Counter, Memory, start, history.append) == Episode(start, 7, 2, True, False)
        assert [t.observation.item() for t in history] == [0, 1]
        assert [t.action for t in history] == [0, 1]
        assert history[-1].lives == 1
        assert history[-1].reward == 2


def test_truncated_episode_counts():
    def capped(start):
        return gym.wrappers.TimeLimit(Counter(start), max_episode_steps=1)

    result = evaluate(capped, Memory, Start(1))
    assert result == Episode(Start(1), 5, 1, False, True)


def test_invalid_action_closes_environment():
    env = Counter(Start(1))
    with pytest.raises(ValueError, match="Invalid action at step 0"):
        evaluate(lambda start: env, lambda: lambda obs, step: 2, env.start)
    assert env.closed


def test_history_preserves_values_when_the_policy_reuses_buffers():
    action = np.zeros(1, dtype=np.float32)

    def choose(obs, step):
        obs[:] = 42  # A policy may normalize observations in place.
        action[0] = step
        return action

    class Mutable(gym.Env):
        action_space = gym.spaces.Box(0, 1, shape=(1,), dtype=np.float32)

        def reset(self, *, seed):
            return np.array([5]), {}

        def step(self, action):
            end = action.item() == 1
            action[:] = -1
            return np.array([6]), 0, end, False, {}

    history = []
    evaluate(lambda start: Mutable(), lambda: choose, Start(0), history.append)
    assert [t.observation.item() for t in history] == [5, 6]
    assert [t.action.item() for t in history] == [0, 1]
