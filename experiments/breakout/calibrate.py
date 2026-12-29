"""Measure paddle travel and delay from public observations before serving."""

from statistics import mean

from hl.breakout import make_env
from hl.chase import LEFT, NOOP, RIGHT
from hl.core import Start
from hl.optics import paddle_edges
from hl.planner import ORIGIN, STRIDE


def edges(obs):
    pair = paddle_edges(obs[-1])
    if pair is None:
        raise ValueError("Paddle not visible during calibration")
    return pair


def main():
    with make_env(Start(0)) as env:
        obs, _ = env.reset(seed=0)
        print("initial", edges(obs))
        for direction in (LEFT, RIGHT, LEFT):
            settled = []
            for i in range(10):
                samples = [edges(env.step(a)[0]) for a in (direction, NOOP, NOOP)]
                if not i:
                    print("first movement and two waits", samples)
                settled.append(samples[-1][0])
            print("left edge after settling", settled)

    # After reversing at the right stop, only commands 3–8 have both
    # edges on screen. Undo each move to estimate the initial actuator state.
    stops = [(x - ORIGIN) / STRIDE + i for i, x in enumerate(settled[2:8], start=3)]
    print("right stop estimate", mean(stops))


if __name__ == "__main__":
    main()
