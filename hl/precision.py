"""Refine the last few paddle commands using time to contact and brick progress."""

import numpy as np

from .chase import LEFT, NOOP, RIGHT, detect_ball, detect_paddle
from .landing import Landing, intercept


class Precision(Landing):
    """Keep Landing's approach, but trade aim variation for accuracy near contact."""

    tolerance_rate = 4.5

    def __init__(self):
        super().__init__()
        self.brick_pixels = 0
        self.last_change = 0

    def __call__(self, obs: np.ndarray, step: int) -> int:
        frame = obs[-1]
        # Estimate progress from the visible brick band. Allow for a few bright
        # pixels from the ball, and reset the count when the board refills.
        pixels = np.count_nonzero(frame[23:37, 4:80] > 30)
        delta = pixels - self.brick_pixels
        if step == 0 or delta < -5 or delta > 150:
            self.brick_pixels = pixels
            self.last_change = step

        ball = detect_ball(frame)
        prediction = intercept(obs, ball) if ball and ball[1] >= 63 else None
        paddle = detect_paddle(frame)
        if prediction is None or paddle is None:
            return super().__call__(obs, step)

        target, remaining = prediction
        tolerance = min(6, max(2.5, self.tolerance_rate * remaining))
        target, tolerance = self.aim(obs, ball, target, remaining, tolerance)

        # Observed full strides are about 12 px, but a late command can move
        # only part of that distance before impact. Account for partial carry
        # from the previous command and permit smaller final corrections.
        carry = self.direction * min(6.5, 2 + 10 * remaining)
        error, tolerance = self.correct(
            obs, ball, target - (paddle + carry), remaining, tolerance, step
        )
        if abs(error) < tolerance:
            self.direction = 0
            return NOOP
        self.direction = 1 if error > 0 else -1
        return RIGHT if self.direction > 0 else LEFT

    def aim(self, obs, ball, target, remaining, tolerance):
        return target, tolerance

    def correct(self, obs, ball, error, remaining, tolerance, step):
        return error + self.offset(step, remaining), tolerance

    def offset(self, step: int, remaining: float) -> int:
        # Vary the contact point after several returns without visible progress.
        if step - self.last_change > 130:
            return 3 if (step // 60) % 2 else -3
        return 0
