"""Count distinct Planner trajectories without saving any game images."""

import argparse
import hashlib
import struct
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from experiments.breakout.verify import verify
from hl.benchmark import openings, save
from hl.breakout import make_env
from hl.core import Episode, Start, Transition, evaluate
from hl.planner import Planner


def fingerprint(start: Start) -> tuple[Episode, str]:
    digest = hashlib.sha256()

    def record(t: Transition):
        # The stack has a fixed shape and dtype. Use a fixed byte order for
        # the action and reward. Exclude opening labels and the raw frame clock.
        digest.update(t.observation.tobytes())
        digest.update(struct.pack(">Bd", t.action, t.reward))

    result = evaluate(make_env, Planner, start, record)
    return result, digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, choices=range(1, 9), default=4)
    args = parser.parse_args()
    groups = defaultdict(list)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for split in ("dev", "article"):
            episodes = []
            for episode, signature in pool.map(fingerprint, openings("breakout", split)):
                episodes.append(episode)
                groups[signature].append((split, episode.start.noops))
            path = Path("runs") / f"planner-{split}-audit.csv"
            save(path, "breakout", split, {"planner": episodes})
            if split == "article":
                print(verify(path, "planner"))
    print(f"Distinct observation/action/reward sequences: {len(groups)}")
    for signature, members in groups.items():
        dev = [k for split, k in members if split == "dev"]
        article = [k for split, k in members if split == "article"]
        print(f"{signature} dev={dev} article={article}")


if __name__ == "__main__":
    main()
