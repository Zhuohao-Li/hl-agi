"""Intercept a descending ball using the last four public Breakout frames."""

import numpy as np

from .chase import (
    FIRE,
    LEFT,
    LEFT_EDGE,
    NOOP,
    PADDLE_ROW,
    RIGHT,
    RIGHT_EDGE,
    detect_ball,
    detect_paddle,
)


def reflect(x: float) -> float:
    """Fold the projected coordinate back between the two outer pixel edges."""
    left, right = LEFT_EDGE - 0.5, RIGHT_EDGE + 0.5
    width = right - left
    return right - abs((x - left) % (2 * width) - width)


def intercept(obs: np.ndarray, ball: tuple[float, float]) -> tuple[float, float] | None:
    """Predict (x, decisions to contact) from one uninterrupted downward segment."""
    x, y = ball
    previous = detect_ball(obs[-2])
    if previous is None or previous[1] >= y:
        return None
    dx, dy = x - previous[0], y - previous[1]
    # Longer baselines reduce pixel rounding noise. Stop at a bounce or occlusion.
    for age in (2, 3):
        older = detect_ball(obs[-1 - age])
        if older is None or older[1] >= previous[1]:
            break
        vx = (x - older[0]) / age
        if vx * dx < 0 or abs(vx - dx) > 1:
            break
        dx, dy = vx, (y - older[1]) / age
        previous = older

    # The ball touches before its center reaches the paddle row. The slowest
    # descending serves move about 1.6 pixels per decision in the resized stack.
    remaining = (PADDLE_ROW - 1.2 - y) / max(1.6, dy)
    return reflect(x + dx * remaining), remaining


class Landing:
    """Return to mid-court between descents, then aim for the reflected intercept."""

    def __init__(self):
        self.direction = 0

    def __call__(self, obs: np.ndarray, step: int) -> int:
        paddle = detect_paddle(obs[-1])
        ball = detect_ball(obs[-1])
        # After a directional command the displayed paddle trails its eventual
        # position by roughly 6.5 pixels, even when the next command is NOOP.
        carry = self.direction * 6.5
        self.direction = 0
        if paddle is None:
            return FIRE

        target = obs.shape[-1] / 2
        tolerance = 6.5
        prediction = intercept(obs, ball) if ball is not None else None
        if prediction is not None:
            target, remaining = prediction
            # Identical hits can repeat indefinitely. Vary contact by ±2 pixels.
            target += 2 * ((step // 200) % 3 - 1)
            if remaining < 1.15:
                tolerance = 3.5

        error = target - (paddle + carry)
        if abs(error) < tolerance:
            return FIRE if ball is None else NOOP
        self.direction = 1 if error > 0 else -1
        return RIGHT if self.direction > 0 else LEFT
