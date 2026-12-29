"""Estimate Breakout geometry in 160×210 screen units from the 84×84 observation."""

import numpy as np

from .chase import LEFT_EDGE, PADDLE_ROW, RIGHT_EDGE, WALL_BLEED

SCALE_X = 84 / 160
SCALE_Y = 84 / 210
BALL_TOP = 38
PADDLE_BRIGHTNESS = 110


def locate(frame: np.ndarray) -> tuple[float, float] | None:
    """Find the brightness centroid between the bricks and the paddle."""
    field = frame[BALL_TOP : PADDLE_ROW - 1, LEFT_EDGE : RIGHT_EDGE + 1].astype(np.float32)
    # Keep dim parts of the ball even when they overlap the wall's fringe.
    field[:, [0, -1]] -= WALL_BLEED
    rows, cols = np.nonzero(field > 0)
    if not len(rows):
        return None
    weights = field[rows, cols]
    total = weights.sum()
    x = (cols * weights).sum() / total + LEFT_EDGE + 0.5
    y = (rows * weights).sum() / total + BALL_TOP + 0.5
    return float(x / SCALE_X), float(y / SCALE_Y)


def paddle_edges(frame: np.ndarray) -> tuple[int, int] | None:
    """Estimate both sides of the paddle from the two partially covered pixels."""
    line = frame[PADDLE_ROW, LEFT_EDGE : RIGHT_EDGE + 1].astype(float)
    line[[0, -1]] -= WALL_BLEED
    cols = np.flatnonzero(line > 1)
    if len(cols):
        left = round((cols[0] + LEFT_EDGE + 1 - line[cols[0]] / PADDLE_BRIGHTNESS) / SCALE_X)
        right = round((cols[-1] + LEFT_EDGE + line[cols[-1]] / PADDLE_BRIGHTNESS) / SCALE_X)
        return left, right
    return None


def paddle_width(frame: np.ndarray, previous: int) -> int:
    """Update only when both edges are visible and the width is plausible."""
    edges = paddle_edges(frame)
    if edges:
        left, right = edges
        # Near a wall, the paddle can be clipped. Keep the last reliable width.
        if 12 <= left <= 130 and right - left in (12, 16):
            return right - left
    return previous
