"""Check a local policy's 31 Breakout scores in an article CSV, without a simulator."""

import argparse
import csv
from collections import Counter
from decimal import Decimal, InvalidOperation
from pathlib import Path

FIELDS = [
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


def verify(path: Path, policy: str) -> str:
    if not policy.strip() or policy.strip().lower() == "reference":
        raise ValueError("Choose a local policy, not the EnvPool reference")

    counts = Counter()
    frames = []
    with path.open(newline="", encoding="utf-8") as stream:
        rows = csv.DictReader(stream, strict=True)
        if rows.fieldnames != FIELDS:
            raise ValueError("Expected the episode CSV header from python -m hl")
        for row in rows:
            name = row["policy"]
            where = f"line {rows.line_num} ({name})"
            if None in row or None in row.values() or not name.strip():
                raise ValueError(f"{where}: incomplete row or extra columns")
            if (row["task"], row["split"]) != ("breakout", "article"):
                raise ValueError(f"{where}: expected breakout/article throughout")

            # Check against the published schedule independently of the runner.
            k = counts[name]
            seed = 743_519 + 43 * k
            if k >= 31:
                raise ValueError(f"{where}: extra opening after 31 episodes")
            if (row["seed"], row["noops"]) != (str(seed), str(k)):
                raise ValueError(f"{where}: expected opening seed={seed}, noops={k}")
            counts[name] += 1
            try:
                steps, end = int(row["steps"]), int(row["frames"])
                score = Decimal(row["score"])
            except (ValueError, InvalidOperation) as exc:
                raise ValueError(f"{where}: invalid steps, frames or score") from exc
            # Only the last action may take fewer than four frames.
            if steps < 1 or not 4 * (steps - 1) < end - k <= 4 * steps or end > 108_000:
                raise ValueError(f"{where}: inconsistent steps={steps}, frames={end}, noops={k}")
            if not score.is_finite() or not 0 <= score <= 864:
                raise ValueError(f"{where}: invalid score {score}")
            if name == policy:
                if row["terminated"] != "True" or row["truncated"] != "False" or end >= 108_000:
                    raise ValueError(f"{where}: expected normal termination before frame 108000")
                if score != 864:
                    raise ValueError(f"{where}: expected 864, got {score} on seed {seed}")
                frames.append(end)

    if not frames:
        raise ValueError(f"Missing policy {policy!r}")
    for name, count in counts.items():
        if count != 31:
            raise ValueError(f"{name}: expected 31 openings, got {count}")
    return f"{policy}: 31/31 at 864, mean=864, frames={min(frames)}..{max(frames)}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--policy", required=True)
    args = parser.parse_args()
    try:
        print(verify(args.csv, args.policy))
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
