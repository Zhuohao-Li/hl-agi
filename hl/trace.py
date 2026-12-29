"""Collect public features and action feedback from a development episode."""

import argparse
import csv
from pathlib import Path

from .benchmark import TASKS, openings
from .chase import detect_ball, detect_paddle
from .core import Transition, evaluate

FIELDS = {
    "breakout": ["ball_x", "ball_y", "paddle_x"],
    "pendulum": ["cart_x", "angle", "cart_velocity", "angular_velocity"],
    "reacher": ["cos1", "cos2", "sin1", "sin2", "goal_x", "goal_y", "v1", "v2", "dx", "dy"],
}


def features(task: str, t: Transition) -> list:
    if task == "breakout":
        frame = t.observation[-1]
        ball = detect_ball(frame)
        return [*(ball or (None, None)), detect_paddle(frame)]
    return t.observation.tolist()


def record(task: str, name: str, index: int, path: Path):
    spec = TASKS[task]
    start = openings(task, "dev")[index]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        actions = ["shoulder", "elbow"] if task == "reacher" else ["action"]
        writer.writerow(["step", *FIELDS[task], *actions, "reward", "lives_after"])

        def feedback(t: Transition):
            action = [t.action] if task == "breakout" else t.action.tolist()
            writer.writerow([t.step, *features(task, t), *action, t.reward, t.lives])

        return evaluate(spec.make_env, spec.policies[name], start, feedback)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("policy", help="One local policy name, e.g. chase or balance")
    parser.add_argument("--index", type=int, choices=range(8), default=0)
    args = parser.parse_args()
    if args.policy not in TASKS[args.task].policies or args.policy == "reference":
        parser.error("Choose an independent implementation for development")
    path = Path("runs") / f"{args.task}-{args.policy}-dev-{args.index}.csv"
    result = record(args.task, args.policy, args.index, path)
    print(result)
    print(path)


if __name__ == "__main__":
    main()
