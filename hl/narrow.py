"""Keep fast shots on the paddle as its visible footprint shrinks."""

import numpy as np

from .chase import LEFT_EDGE, PADDLE_ROW, RIGHT_EDGE, WALL_BLEED, detect_ball
from .edge import Edge, leaving_wall


class Narrow(Edge):
    """Spend less of the usable paddle width on varying the outbound angle."""

    def correct(self, obs, ball, error, remaining, tolerance, step):
        x, y = ball
        old_x, old_y = detect_ball(obs[-2])
        dx, dy = x - old_x, y - old_y
        row = obs[-1, PADDLE_ROW, LEFT_EDGE : RIGHT_EDGE + 1]
        narrow = np.count_nonzero(row > WALL_BLEED) <= 7

        # A ball moving away from the paddle center may cross its edge before
        # the next command takes effect. Reserve half the visible width.
        if 1 <= remaining <= 1.1 and dy > 3 and error * dx > 0:
            tolerance = min(tolerance, 2.9 if narrow else 3.5)

        # Three pixels of intentional offset consume nearly half a narrow
        # paddle. Allow a longer rally before trying to change the return.
        fast = narrow and dy > 4.5 and 0.9 < remaining < 1.6
        if fast and not leaving_wall(x, dx) and step - self.last_change <= 360:
            return error, tolerance
        return error + self.offset(step, remaining), tolerance
