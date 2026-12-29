"""Export small, offline trajectory comparisons with python -m demos.export."""

import json
from itertools import accumulate
from pathlib import Path

import gymnasium as gym

from hl import pendulum, reacher
from hl.core import Start, evaluate

SEEDS = (0, 5)
OUTPUT = Path(__file__).with_name("traces.js")


def pose(task, obs):
    """Keep metres and radians. Never pass simulator internals to a policy."""
    if task is pendulum:
        return obs[:2]  # cart position, pole angle
    elbow = reacher.UPPER_ARM * obs[[0, 2]]
    target = obs[4:6]
    tip = target + obs[8:10]
    return (*elbow, *tip, *target)


def record(task, policy, seed):
    poses, rewards = [], []

    class Recorder(gym.ObservationWrapper):
        # Include both the initial observation and the terminal one. A feedback
        # callback alone only gets observations from before the action.
        def observation(self, obs):
            poses.append([round(float(value), 6) for value in pose(task, obs)])
            return obs

    def observe(start):
        return Recorder(task.make_env(start))

    episode = evaluate(observe, policy, Start(seed), lambda t: rewards.append(t.reward))
    totals = accumulate(rewards, initial=0)
    return {
        "name": policy.__name__,
        "terminated": episode.terminated,
        "frames": [[round(score, 6), *state] for score, state in zip(totals, poses, strict=True)],
    }


def export():
    tasks = {}
    for name, task, policies in (
        ("pendulum", pendulum, (pendulum.Tilt, pendulum.Balance)),
        ("reacher", reacher, (reacher.Reach, reacher.Steer)),
    ):
        with task.make_env(Start(0)) as env:
            tasks[name] = {
                "id": env.spec.id,
                "dt": env.unwrapped.dt,
                "seeds": {
                    seed: [record(task, policy, seed) for policy in policies] for seed in SEEDS
                },
            }
    return "const TRACES = " + json.dumps(tasks, separators=(",", ":"), allow_nan=False) + ";\n"


if __name__ == "__main__":
    OUTPUT.write_text(export(), encoding="utf-8")
