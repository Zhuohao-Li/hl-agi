"""Episode boundary between a coding agent and the policy it writes."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import gymnasium as gym
import numpy as np

type Policy = Callable[[np.ndarray, int], Any]


@dataclass(frozen=True)
class Start:
    seed: int
    noops: int = 0


@dataclass(frozen=True)
class Episode:
    start: Start
    score: float
    steps: int
    terminated: bool
    truncated: bool
    frames: int | None = None


@dataclass(frozen=True)
class Transition:
    """Feedback for the developer, never passed to the policy."""

    step: int
    observation: np.ndarray
    action: Any
    reward: float
    lives: int | None


def evaluate(
    make_env: Callable[[Start], gym.Env],
    make_policy: Callable[[], Policy],
    start: Start,
    feedback: Callable[[Transition], None] | None = None,
) -> Episode:
    """One fresh policy per start. Keep both kinds of episode endings in the results."""
    policy = make_policy()
    with make_env(start) as env:
        obs, info = env.reset(seed=start.seed)
        total = float(info.get("opening_reward", 0.0))
        step = 0
        while True:
            action = policy(obs, step)
            if not env.action_space.contains(action):
                raise ValueError(f"Invalid action at step {step}: {action!r}")
            previous = obs.copy() if feedback else None
            obs, reward, terminated, truncated, info = env.step(action)
            total += float(reward)
            if feedback:
                feedback(Transition(step, previous, action, float(reward), info.get("lives")))
            step += 1
            if terminated or truncated:
                return Episode(
                    start,
                    total,
                    step,
                    bool(terminated),
                    bool(truncated),
                    info.get("episode_frame_number"),
                )
