"""Run local and published controllers from identical EnvPool resets."""

import csv
import sys
from contextlib import closing
from itertools import batched

import gymnasium as gym
import numpy as np
from envpool import make_gymnasium
from envpool.heuristic import StatefulHeuristic, rollout
from envpool.mujoco.gym.heuristic import InvertedPendulum, Reacher

from hl import pendulum, reacher

from .replay import SEEDS

TASKS = (
    (InvertedPendulum, pendulum.Tilt, pendulum.Balance),
    (Reacher, reacher.Reach, reacher.Steer),
)


class Local(StatefulHeuristic):
    """Adapt a single-player policy to EnvPool's per-slot lifecycle."""

    def __init__(self, task, factory):
        self.task = task
        self.factory = factory

    def _reset(self):
        self.policy = self.factory()

    def _act_one(self, obs, step):
        return self.policy(obs, step)

    def _outcome(self, obs, reward, terminated):
        return "terminated" if terminated else "truncated"


def run_batch(controller, seeds):
    """Return initial observations in seed order plus each slot's first episode."""
    with closing(
        make_gymnasium(
            controller.task,
            num_envs=len(seeds),
            num_threads=min(2, len(seeds)),
            seed=list(seeds),
            **controller.env_options,
        )
    ) as pool:
        initial = pool.reset()
        obs, info = initial
        starts = obs[np.argsort(info["env_id"])]
        # rollout tracks slots by env_id, removing them immediately on completion.
        episodes = rollout(controller, seeds, initial, pool.step)
        if tuple(e.seed for e in episodes) != tuple(seeds):
            raise ValueError("EnvPool returned episodes out of seed order")
        return starts, episodes


def paired(reference, baseline, improved, seeds=SEEDS):
    """Check both local runs against the reference before comparing scores."""
    task = reference.task
    with gym.make(task) as gym_env:
        for batch in batched(seeds, 32):
            starts, original = run_batch(reference(), batch)
            first, before = run_batch(Local(task, baseline), batch)
            second, after = run_batch(Local(task, improved), batch)
            if not np.array_equal(starts, first) or not np.array_equal(starts, second):
                raise ValueError(f"Unpaired EnvPool resets for {task}")
            for obs, a, b, ref in zip(starts, before, after, original, strict=True):
                gym_obs, _ = gym_env.reset(seed=ref.seed)
                yield (
                    task,
                    ref.seed,
                    float(np.max(np.abs(gym_obs - obs))),
                    baseline.__name__,
                    a.score,
                    a.steps,
                    improved.__name__,
                    b.score,
                    b.steps,
                    ref.score,
                    ref.steps,
                )


def main():
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "task",
            "seed",
            "gym_initial_max_abs_diff",
            "baseline",
            "baseline_score",
            "baseline_steps",
            "improved",
            "improved_score",
            "improved_steps",
            "reference_score",
            "reference_steps",
        ]
    )
    for task in TASKS:
        writer.writerows(paired(*task))


if __name__ == "__main__":
    main()
