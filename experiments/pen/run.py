"""Run the upstream CPU evaluator on paired drops and collect its printed scores."""

import argparse
import csv
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from math import isfinite
from pathlib import Path
from statistics import mean

from prepare import CACHE, verify

CASES = {
    "standard": (),
    "thick": ("--thick",),
    "adjusted": ("--thick", str(CACHE / "365b-thick.py")),
}


def parse(stdout, seeds):
    rows = {}
    for line in stdout.splitlines():
        if line.startswith("Passed "):
            continue
        seed, turns, effective, unit, result = line.split()
        if (effective, unit) != ("effective", "turns") or result not in {"PASS", "FAIL"}:
            raise ValueError(f"Unexpected score: {line}")
        seed, turns = int(seed), float(turns)
        if not isfinite(turns) or turns < 0:
            raise ValueError(f"Invalid turns for {seed}")
        if seed in rows:
            raise ValueError(f"Duplicate seed {seed}")
        rows[seed] = (int(result == "PASS"), turns)
    if rows.keys() != set(seeds):
        raise ValueError(f"Missing or unexpected seeds in {seeds}")
    return rows


def evaluate(job):
    case, seeds = job
    command = [
        sys.executable,
        "-I",
        str(CACHE / "eval.py"),
        *CASES[case],
        "--seed",
        str(seeds.start),
        "--trials",
        str(len(seeds)),
    ]
    env = dict(
        os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1"
    )
    output = subprocess.check_output(command, env=env, text=True)
    return case, parse(output, seeds)


def report(results, seeds, output):
    writer = csv.writer(output, lineterminator="\n")
    columns = [f"{case}_{metric}" for case in CASES for metric in ("pass", "turns")]
    writer.writerow(["seed", *columns])
    for seed in seeds:
        writer.writerow([seed, *(value for case in CASES for value in results[case][seed])])
    for case in CASES:
        passed, turns = zip(*(results[case][seed] for seed in seeds), strict=True)
        print(
            f"{case}: {sum(passed)}/{len(seeds)} ({mean(passed):.2%}), "
            f"{mean(turns):.2f} mean effective turns"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=845230)
    parser.add_argument("--trials", type=int, default=128)
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--output", type=Path, default=CACHE / "paired.csv")
    args = parser.parse_args()
    if args.seed < 0 or args.trials < 1:
        parser.error("Use a nonnegative seed and a positive trial count")
    verify()
    seeds = range(args.seed, args.seed + args.trials)
    size = (len(seeds) + args.jobs - 1) // args.jobs
    batches = [seeds[i : i + size] for i in range(0, len(seeds), size)]
    jobs = [(case, batch) for case in CASES for batch in batches]
    results = {case: {} for case in CASES}
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for case, rows in pool.map(evaluate, jobs):
            results[case].update(rows)
            print(f"{case}: {len(results[case])}/{len(seeds)} evaluated", flush=True)
    with args.output.open("w", newline="", encoding="utf-8") as output:
        report(results, seeds, output)


if __name__ == "__main__":
    main()
