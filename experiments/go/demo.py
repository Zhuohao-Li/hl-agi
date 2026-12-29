"""Audit archived 19×19 matches and inspect a position from one game."""

import argparse
import csv
import gzip
from collections import Counter
from hashlib import sha256
from io import BytesIO
from itertools import product
from pathlib import Path
from urllib.request import urlopen

REVISION = "e474aa969ba603e232554e2f2ac97b1f5824fb5d"
CACHE = Path(__file__).resolve().parents[2] / ".cache" / "go"
ARCHIVES = {
    ("6.2", "cold"): "460b02fa6506f575b7cc8fe6363c674c8f396cce545e76946635f07d62cef07c",
    ("6.2", "endpoint"): "63991af476099ca6a3e51e2a3c5297bd3c2cee94239a0b627a1834ee132513a6",
    ("6.3", "cold"): "59e6c66169983c60f1de19ebe0eb0a2079a6f9c3768d4b6c2981924aa34b6449",
    ("6.3", "endpoint"): "b78a017da06585bde74d9692df314bfcb22dff73c6ceedc0d592cf7ef1eba84a",
}
RIVALS = ("pachi", "gnu", "kata")
SIZE = 19
PASS = SIZE * SIZE


def archive(version, stage, directory=CACHE):
    path = directory / f"{version}-{stage}.csv.gz"
    if path.exists():
        data = path.read_bytes()
    else:
        url = (
            f"https://raw.githubusercontent.com/Trinkle23897/beating-neural-nets/"
            f"{REVISION}/go/{version}/{stage}.csv.gz"
        )
        with urlopen(url, timeout=60) as response:
            data = response.read()
    if sha256(data).hexdigest() != ARCHIVES[version, stage]:
        raise ValueError(f"SHA-256 mismatch: {path}")
    if not path.exists():
        directory.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    with gzip.open(BytesIO(data), "rt", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def outcome(row):
    """Both saved black-minus-white margins must agree on the winner."""
    if not row["diff"] or not row["peer_diff"]:
        return "unresolved"
    a, b = float(row["diff"]), float(row["peer_diff"])
    if a * b <= 0:
        return "unresolved"
    return "win" if (a > 0) == (row["side"] == "B") else "loss"


def opening(moves):
    if not moves:
        return "missing"
    y, x = divmod(int(moves.partition(" ")[0]), SIZE)
    # Treat rotations and reflections of the same corner move as equivalent.
    a, b = sorted((min(1 + y, SIZE - y), min(1 + x, SIZE - x)))
    return f"{a}-{b}"


def summarize(rows):
    games = {(row["rival"], row["seed"], row["side"]) for row in rows}
    seeds = {row["seed"] for row in rows}
    if len(seeds) != 256 or len(games) != len(rows) or games != set(product(RIVALS, seeds, "BW")):
        raise ValueError("Expected one black and one white game per seed and opponent")
    wins, unresolved, starts = Counter(), Counter(), Counter()
    for row in rows:
        rival, side = row["rival"], row["side"]
        result = outcome(row)
        if result != row["result"]:
            raise ValueError(f"Inconsistent result: {rival} {row['seed']} {side}")
        if result == "win":
            wins[rival, side] += 1
        elif result == "unresolved":
            unresolved[rival] += 1
        if side == "B":
            starts[opening(row["moves"])] += 1
    for rival in RIVALS:
        black, white = wins[rival, "B"], wins[rival, "W"]
        total = black + white
        print(
            f"  {rival:<5} {total:3}/512 ({total / 512:6.2%})  "
            f"B {black:3}/256  W {white:3}/256  unresolved {unresolved[rival]:2}"
        )
    print("  First move as black:", ", ".join(f"{k}: {n}" for k, n in starts.most_common()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    for version, stage in ARCHIVES:
        print(version, stage)
        summarize(archive(version, stage))


if __name__ == "__main__":
    main()
