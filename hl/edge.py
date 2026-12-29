"""Anticipate fast rebounds near a side wall."""

from math import copysign

from .chase import detect_ball
from .landing import reflect
from .precision import Precision


def leaving_wall(x: float, dx: float) -> bool:
    return (x < 9 and 0 < dx < 3) or (x > 74 and -3 < dx < 0)


class Edge(Precision):
    """Tighten the interception window and protect late course corrections."""

    tolerance_rate = 3.75

    def aim(self, obs, ball, target, remaining, tolerance):
        # A four-frame interval straddling a bounce can hide most horizontal
        # motion. Recover the free-flight speed only on fast inward descents.
        x, y = ball
        old_x, old_y = detect_ball(obs[-2])  # A valid intercept requires both samples.
        dx = x - old_x
        if leaving_wall(x, dx) and 66 < y < 70 and y - old_y > 4.5:
            target = reflect(x + copysign(4.2, dx) * remaining)
            tolerance = min(tolerance, 3.5)
        return target, tolerance

    def offset(self, step: int, remaining: float) -> int:
        if self.direction and remaining < 1.4:
            # A last-second change of aim can undo the previous correction.
            return 0
        return super().offset(step, remaining)
