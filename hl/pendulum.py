"""Gymnasium's InvertedPendulum-v5, with the article's seed range."""

import gymnasium as gym
import numpy as np

from .core import Start


def article_starts() -> tuple[Start, ...]:
    return tuple(Start(seed) for seed in range(60_040_000, 60_040_256))


def make_env(start: Start) -> gym.Env:
    if start.noops:
        raise ValueError("Pendulum starts do not include an opening wait")
    return gym.make("InvertedPendulum-v5")


def force(value: float) -> np.ndarray:
    return np.array([max(-3.0, min(3.0, value))], dtype=np.float32)


class Tilt:
    """Drive the cart under the pole in proportion to the current lean."""

    def __call__(self, obs: np.ndarray, step: int) -> np.ndarray:
        return force(4 * obs[1])


class Balance:
    """Tip the pole back toward the center before the cart runs out of rail."""

    def __call__(self, obs: np.ndarray, step: int) -> np.ndarray:
        x, angle, velocity, spin = obs
        # A brief push outward tilts the pole inward. Angle feedback then
        # reverses the cart and catches it. Velocity anticipates the drift.
        return force(4 * angle + 0.6 * spin + 0.5 * (x + velocity))
