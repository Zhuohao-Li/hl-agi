"""Reproduce two single-rule changes to Planner on the affected development starts."""

import csv
import sys
from unittest.mock import patch

import numpy as np

from hl import planner
from hl.breakout import make_env
from hl.core import Start, Transition, evaluate
from hl.optics import paddle_width
from hl.planner import Planner, aim_offset


def capped_offset(step: int, stalled: int) -> float:
    # Preserve the normal direction and timing, clipping only the largest offset.
    return max(-6.0, min(6.0, aim_offset(step, stalled)))


class AlwaysMeasure(Planner):
    def __call__(self, obs: np.ndarray, step: int) -> int:
        # The base class already measures the stationary paddle.
        if self.direction != 0:
            self.width = paddle_width(obs[-1], self.width)
        return super().__call__(obs, step)


def trial(index: int, name: str, policy: type[Planner] = Planner) -> tuple:
    last_reward = None

    def record(transition: Transition):
        nonlocal last_reward
        if transition.reward > 0:
            last_reward = transition.step

    run = evaluate(make_env, policy, Start(index, index), record)
    return (
        name,
        run.start.seed,
        run.start.noops,
        run.score,
        last_reward,
        run.steps,
        run.frames,
        run.terminated,
        run.truncated,
    )


def main():
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "policy",
            "seed",
            "noops",
            "score",
            "last_reward_step",
            "decisions",
            "frames",
            "terminated",
            "truncated",
        ]
    )
    writer.writerow(trial(3, "always_measure", AlwaysMeasure))
    writer.writerow(trial(3, "planner"))
    with patch.object(planner, "aim_offset", capped_offset):
        writer.writerow(trial(0, "offset_cap_6"))
    writer.writerow(trial(0, "planner"))


if __name__ == "__main__":
    main()
