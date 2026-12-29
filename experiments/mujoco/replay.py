"""Replay EnvPool's v5 controllers and compare every episode with the blog."""

import csv
import hashlib
import sys
from collections import defaultdict
from contextlib import closing
from itertools import batched
from pathlib import Path
from statistics import mean
from urllib.request import urlopen

REVISION = "e474aa969ba603e232554e2f2ac97b1f5824fb5d"
URL = f"https://raw.githubusercontent.com/Trinkle23897/beating-neural-nets/{REVISION}/results/mujoco-episodes.csv"
SHA256 = "ed6767bd36ad9f7327c46ee596be247c338cb412312f8d1b9b8b3bb6fa3c0ed1"
ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / ".cache" / "mujoco" / "mujoco-episodes.csv"
SEEDS = range(60_040_000, 60_040_256)


def references(cache: Path = CACHE):
    if cache.exists():
        data = cache.read_bytes()
    else:
        with urlopen(URL, timeout=30) as response:
            data = response.read()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError(f"Unexpected reference data. Check {cache} and {URL}")
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(data)
    tasks = defaultdict(dict)
    for row in csv.DictReader(data.decode().splitlines()):
        tasks[row["task"]][int(row["seed"])] = (
            float(row["score"]),
            int(row["steps"]),
            row["outcome"],
        )
    return tasks


def replay(name):
    from envpool import make_gymnasium
    from envpool.heuristic import rollout
    from envpool.mujoco.gym import heuristic

    policy = getattr(heuristic, name.removesuffix("-v5"))()
    # Keep EnvPool 1.4.0's batch size, but limit this run to two simulation workers.
    for seeds in batched(SEEDS, 32):
        pool = make_gymnasium(
            policy.task, num_envs=len(seeds), seed=list(seeds), num_threads=2, **policy.env_options
        )
        with closing(pool):
            yield from rollout(policy, seeds, pool.reset(), pool.step, None)


def compare(expected, episodes):
    scores = []
    exact = same_steps = same_outcome = 0
    for seed, run in zip(expected, episodes, strict=True):
        if seed != run.seed:
            raise ValueError(f"Expected seed {seed}, got {run.seed}")
        score, steps, outcome = expected[seed]
        scores.append(run.score)
        same_steps += run.steps == steps
        same_outcome += run.outcome == outcome
        exact += (run.score, run.steps, run.outcome) == (score, steps, outcome)
    reference = mean(row[0] for row in expected.values())
    measured = mean(scores)
    return (
        len(scores),
        exact,
        same_steps,
        same_outcome,
        f"{reference:.6f}",
        f"{measured:.6f}",
        f"{measured - reference:+.6f}",
    )


def main():
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        ["task", "n", "exact", "same_steps", "same_outcome", "reference", "measured", "delta"]
    )
    for name, expected in references().items():
        if list(expected) != list(SEEDS):
            raise ValueError(f"{name} has missing or out-of-order starts")
        writer.writerow((name, *compare(expected, replay(name))))
        sys.stdout.flush()


if __name__ == "__main__":
    main()
