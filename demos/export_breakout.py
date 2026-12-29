"""Build the offline Breakout comparison with python -m demos.export_breakout."""

import csv
import json
from pathlib import Path

from experiments.breakout.verify import verify

SOURCE = Path(__file__).resolve().parents[1] / "experiments" / "breakout" / "article.csv"
OUTPUT = Path(__file__).with_name("breakout-data.js")


def export(path: Path = SOURCE) -> str:
    # The verifier checks that every policy uses the same 31 ordered openings.
    verify(path, "planner")
    starts = []
    policies = {}
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            name = row["policy"]
            if name == "planner":
                starts.append({"noops": int(row["noops"]), "seed": int(row["seed"])})
            score = float(row["score"])
            policies.setdefault(name, []).append(
                {
                    "score": int(score) if score.is_integer() else score,
                    "steps": int(row["steps"]),
                    "frames": int(row["frames"]),
                }
            )
    data = json.dumps(
        {"starts": starts, "policies": policies}, separators=(",", ":"), allow_nan=False
    )
    return f"window.BREAKOUT = {data};\n"


if __name__ == "__main__":
    OUTPUT.write_text(export(), encoding="utf-8")
