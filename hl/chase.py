"""Reactive Breakout baseline using only the latest 84×84 grayscale frame."""

import numpy as np

NOOP, FIRE, RIGHT, LEFT = range(4)

# After resizing, both walls bleed into the first and last playable columns.
LEFT_EDGE, RIGHT_EDGE = 4, 79
WALL_BLEED = 28
PADDLE_ROW = 76


def detect_ball(frame: np.ndarray) -> tuple[float, float] | None:
    """Return (x, y) while the ball is between the bricks and the paddle."""
    top = 38
    field = frame[top : PADDLE_ROW - 1, LEFT_EDGE : RIGHT_EDGE + 1]
    ys, xs = np.nonzero(field > WALL_BLEED)
    if not xs.size:
        return None
    return float(xs.mean() + LEFT_EDGE), float(ys.mean() + top)


def detect_paddle(frame: np.ndarray) -> float | None:
    """Estimate the paddle center on the row where it is brightest."""
    row = frame[PADDLE_ROW, LEFT_EDGE : RIGHT_EDGE + 1]
    xs = np.flatnonzero(row > WALL_BLEED)
    return float(xs.mean() + LEFT_EDGE) if xs.size else None


class Chase:
    """Keep the visible ball over the paddle, without predicting its path."""

    def __call__(self, obs: np.ndarray, step: int) -> int:
        frame = obs[-1]
        ball = detect_ball(frame)
        if ball is None:
            # Serves also work after losing a life. FIRE is inert during play.
            return FIRE
        paddle = detect_paddle(frame)
        if paddle is None or abs(ball[0] - paddle) <= 4:  # half a paddle
            return NOOP
        return RIGHT if ball[0] > paddle else LEFT
