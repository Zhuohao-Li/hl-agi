"""Plan fast Breakout returns using visible motion and the previous commands."""

from math import floor

import numpy as np

from .chase import LEFT, NOOP, RIGHT
from .optics import locate, paddle_width
from .precision import Precision

# A full four-frame command travels about 23 screen pixels. The actuator
# continues past the visible right stop, so reversing can take extra commands.
ORIGIN = 4.6
STRIDE = 22.85
RIGHT_STOP = 8.3
DELAY = 1.7  # raw frames

type Point = tuple[float, float]


def clamp(position: float) -> float:
    return min(RIGHT_STOP, max(0.0, position))


def plan(position: float, width: int, target: float, budget: float) -> tuple[int, bool]:
    """Choose the next direction and whether it is the last useful command."""
    if budget < 0:
        return 0, False
    moves = floor(budget / 4)
    fraction = budget / 4 - moves
    best = float("inf")
    direction = 0
    # Enumerate net travel in whole commands, then the fractional movement
    # possible before contact. Prefer shorter paths for near-equivalent hits.
    for distance in range(-moves, moves + 1):
        base = clamp(position + distance)
        for last in (0, 1, -1):
            left = max(8, min(144, ORIGIN + STRIDE * (base + last * fraction)))
            error = abs(left + width / 2 - target) + 0.2 * abs(distance) + 0.01 * abs(last)
            if error < best:
                best = error
                direction = last if not moves else (distance > 0) - (distance < 0)
    return direction, moves == 0


def fast_intercept(ball: Point, previous: Point) -> tuple[float, float]:
    """Project fast flight in screen pixels and raw frames, reflecting at both walls."""
    x, y = ball
    dx = x - previous[0]
    if abs(dx) < 6.5:
        # The four frames straddled a wall bounce. Aim back into the court.
        dx = 1 if x < 80 else -1
    eta = (188 - y) / 3.375
    projected = x + (2 if dx > 0 else -2) * eta
    return 151 - abs((projected - 9) % 284 - 142), eta


def aim_offset(step: int, stalled: int) -> float:
    """Try progressively wider contacts when the brick band stops changing."""
    if stalled <= 200:
        return 0.0
    bias = min(6.0, 1.5 * (stalled // 200)) if stalled < 1200 else 7.5
    return bias if (step // 47) % 2 else -bias


class Planner(Precision):
    """Replan each fast descent until the last command that can affect contact."""

    def __init__(self):
        super().__init__()
        self.position = (99 - ORIGIN) / STRIDE
        self.width = 16
        self.locked = False
        self.previous: Point | None = None
        self.band_pixels = 0
        self.last_hit = 0

    def __call__(self, obs: np.ndarray, step: int) -> int:
        frame = obs[-1]
        previous = self.previous
        ball = locate(frame)
        self.previous = ball
        if self.direction == 0:  # Moving paddle trails can mimic the wider size.
            self.width = paddle_width(frame, self.width)

        # Precision only sees the slow phases. Track progress on every frame
        # for the fast controller, ignoring small changes from the ball itself.
        pixels = int(np.count_nonzero(frame[23:37, 4:80] > 30))
        if pixels < self.band_pixels - 5 or pixels > self.band_pixels + 100:
            self.band_pixels = pixels
            self.last_hit = step

        if ball is None or previous is None or ball[1] <= previous[1]:
            self.locked = False
        if self.locked:
            self.direction = 0
            action = NOOP
        elif ball and previous and ball[1] - previous[1] >= 11.5 and 123 < ball[1] < 185:
            target, eta = fast_intercept(ball, previous)
            target += aim_offset(step, step - self.last_hit)
            self.direction, self.locked = plan(self.position, self.width, target, eta - DELAY)
            action = {0: NOOP, 1: RIGHT, -1: LEFT}[self.direction]
        else:
            action = super().__call__(obs, step)

        self.position = clamp(self.position + self.direction)
        return action
