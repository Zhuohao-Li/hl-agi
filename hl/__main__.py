"""Run a reproducible side-by-side policy comparison."""

import argparse
from importlib.util import find_spec
from pathlib import Path

from .benchmark import TASKS, compare, openings, save, summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("--split", choices=("dev", "article"), default="dev")
    parser.add_argument("--policies", nargs="+", help="Compare against the first policy listed")
    parser.add_argument("--jobs", type=int, choices=range(1, 9), default=2)
    parser.add_argument("--output", type=Path, help="Episode CSV, defaults to runs/TASK-SPLIT.csv")
    args = parser.parse_args()
    available = TASKS[args.task].policies
    names = args.policies or [name for name in available if name != "reference"]
    if len(set(names)) != len(names) or not set(names) <= available.keys():
        parser.error(f"Choose distinct policies from: {', '.join(available)}")
    if "reference" in names and find_spec("envpool") is None:
        parser.error("For the published policy first run: uv sync --locked --extra reference")
    starts = openings(args.task, args.split)
    results = compare(args.task, names, starts, args.jobs)
    for line in summarize(results):
        print(line)
    path = args.output or Path("runs") / f"{args.task}-{args.split}.csv"
    save(path, args.task, args.split, results)
    print(path)


if __name__ == "__main__":
    main()
