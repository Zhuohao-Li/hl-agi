"""Compare successive policies on identical openings, including every loss."""

import csv
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from statistics import mean

import gymnasium as gym

from . import breakout, pendulum, reacher
from .chase import Chase
from .core import Episode, Policy, Start, evaluate
from .edge import Edge
from .landing import Landing
from .narrow import Narrow
from .planner import Planner
from .precision import Precision


@dataclass(frozen=True)
class Task:
    make_env: Callable[[Start], gym.Env]
    article_starts: Callable[[], tuple[Start, ...]]
    policies: dict[str, Callable[[], Policy]]


TASKS = {
    "breakout": Task(
        breakout.make_env,
        breakout.article_starts,
        {
            "chase": Chase,
            "landing": Landing,
            "precision": Precision,
            "edge": Edge,
            "narrow": Narrow,
            "planner": Planner,
            "reference": breakout.reference,
        },
    ),
    "pendulum": Task(
        pendulum.make_env,
        pendulum.article_starts,
        {"tilt": pendulum.Tilt, "balance": pendulum.Balance},
    ),
    "reacher": Task(
        reacher.make_env, reacher.article_starts, {"reach": reacher.Reach, "steer": reacher.Steer}
    ),
}


def openings(task: str, split: str) -> tuple[Start, ...]:
    if split == "dev":
        return tuple(Start(i, i if task == "breakout" else 0) for i in range(8))
    if split == "article":
        return TASKS[task].article_starts()
    raise ValueError(f"Unknown split: {split}")


def play(task: str, policy: str, start: Start) -> Episode:
    spec = TASKS[task]
    return evaluate(spec.make_env, spec.policies[policy], start)


def compare(
    task: str, policies: list[str], starts: tuple[Start, ...], jobs: int
) -> dict[str, list[Episode]]:
    if not policies or len(set(policies)) != len(policies):
        raise ValueError("Specify distinct policies")
    if not starts or len(set(starts)) != len(starts):
        raise ValueError("Specify distinct starts")
    results = {name: [] for name in policies}
    # Keep submission order even when a slow episode completes last.
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        pending = [
            (name, pool.submit(play, task, name, start))
            for start, name in product(starts, policies)
        ]
        for name, future in pending:
            results[name].append(future.result())
    return results


def summarize(results: dict[str, list[Episode]]) -> list[str]:
    baseline = next(iter(results.values()))
    lines = []
    for name, runs in results.items():
        if [r.start for r in runs] != [r.start for r in baseline]:
            raise ValueError("The starts are not paired")
        scores = [run.score for run in runs]
        line = f"{name}: n={len(scores)} mean={mean(scores):.4f} min={min(scores):.4f} max={max(scores):.4f}"
        if runs is not baseline:
            deltas = [r.score - b.score for r, b in zip(runs, baseline, strict=True)]
            won = sum(d > 0 for d in deltas)
            lost = sum(d < 0 for d in deltas)
            line += f" delta={mean(deltas):+.4f} W/T/L={won}/{len(deltas) - won - lost}/{lost}"
        lines.append(line)
    return lines


def save(path: Path, task: str, split: str, results: dict[str, list[Episode]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(
            [
                "task",
                "split",
                "policy",
                "seed",
                "noops",
                "score",
                "steps",
                "terminated",
                "truncated",
                "frames",
            ]
        )
        for name, runs in results.items():
            for run in runs:
                writer.writerow(
                    [
                        task,
                        split,
                        name,
                        run.start.seed,
                        run.start.noops,
                        run.score,
                        run.steps,
                        run.terminated,
                        run.truncated,
                        run.frames,
                    ]
                )
