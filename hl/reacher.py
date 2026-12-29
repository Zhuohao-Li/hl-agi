"""Two-link arm policies using only Reacher-v5's ten public features."""

import math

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


FOREARM = 0.11
DT = 0.02
# A 0.1 shoulder command changes angular velocity by ~0.396 rad/s in one step.
# Free motion retains ~98% of velocity each step.
ACCEL = 4.0 * DT  # angle per step squared for a unit command
DRAG = 0.02


def _turn(angle: float) -> float:
    """Shortest signed shoulder turn. The elbow cannot wrap around."""
    return (angle + math.pi) % (2 * math.pi) - math.pi


def _joint_goal(target, angles):
    """Two inverse kinematic solutions, subject to a 3 radian elbow stop."""
    x, y = target
    a, b = UPPER_ARM, FOREARM
    cosine = (x * x + y * y - a * a - b * b) / (2 * a * b)
    bend = math.acos(min(1.0, max(math.cos(3.0), cosine)))
    bearing = math.atan2(y, x)
    offset = math.atan2(b * math.sin(bend), a + b * math.cos(bend))
    options = ((bearing - offset, bend), (bearing + offset, -bend))
    return min(options, key=lambda q: math.hypot(_turn(q[0] - angles[0]), q[1] - angles[1]))


class Steer:
    """Pick an elbow branch once, then replan acceleration and braking every step."""

    def __call__(self, obs: np.ndarray, step: int) -> np.ndarray:
        angles = np.arctan2(obs[2:4], obs[:2])
        if step == 0:
            self.goal = _joint_goal(obs[4:6], angles)
        delta = self.goal - angles
        delta[0] = _turn(delta[0])

        if step == 0:
            # Approximate travel cost at duration n by distance*n/2 plus
            # minimum braking effort 12*||delta||^2 / (ACCEL^2 * n^3).
            distance = max(math.hypot(*obs[8:10]), 0.001)
            self.arrival = round((72 * (delta @ delta) / (ACCEL**2 * distance)) ** 0.25)

        n = max(2, self.arrival - step)
        v = DT * obs[6:8]
        # First acceleration of the minimum-energy sequence ending at rest.
        accel = 6 * (delta - n * v / 2) / (n * (n + 1)) - v / n
        return np.clip((accel + DRAG * v) / ACCEL, -1, 1).astype(np.float32)
