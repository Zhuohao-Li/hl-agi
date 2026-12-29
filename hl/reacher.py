"""Two-link arm policies using only Reacher-v5's ten public features."""

import gymnasium as gym
import numpy as np

from .core import Start

UPPER_ARM = 0.10  # metres, inferred from observed fingertip positions


def article_starts() -> tuple[Start, ...]:
    return tuple(Start(seed) for seed in range(60_040_000, 60_040_256))


def make_env(start: Start) -> gym.Env:
    if start.noops:
        raise ValueError("Reacher starts do not include an opening wait")
    return gym.make("Reacher-v5")


class Reach:
    """Pull the fingertip towards the target, with damping at each joint."""

    def __call__(self, obs: np.ndarray, step: int) -> np.ndarray:
        tip = obs[4:6] + obs[8:10]
        elbow = UPPER_ARM * obs[[0, 2]]
        dx, dy = -obs[8:10]
        # Torque = lever arm crossed with the force towards the target.
        torque = np.array([x * dy - y * dx for x, y in (tip, tip - elbow)])
        return np.clip(10 * torque - 0.03 * obs[6:8], -1, 1).astype(np.float32)
