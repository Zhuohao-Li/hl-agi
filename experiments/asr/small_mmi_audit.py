"""Verify a completed compact MMI training run from its Kaldi logs.

python -m experiments.asr.small_mmi_audit runs/hl-mmi/en
python -m experiments.asr.small_mmi_audit runs/hl-mmi-zh/zh

Count from the aligned training partition, after any SAT exclusions. A failed
denominator search must explain a missing lattice in every EBW iteration.
"""

import argparse
import json
import re
from pathlib import Path

UPDATES = 4


def _keys(path):
    rows = [row.split()[0] for row in path.read_text().splitlines()]
    if not rows or len(set(rows)) != len(rows):
        raise ValueError(f"Empty or duplicate training IDs in {path}")
    return set(rows)


def _log(path):
    text = path.read_text()
    if not text.rstrip().rpartition("\n")[2].startswith("# Ended (code 0)"):
        raise ValueError(f"Unfinished or failed job in {path}")
    return text


def _expect(text, path, pattern, *values):
    matches = re.findall(pattern, text)
    if matches != [tuple(map(str, values))]:
        raise ValueError(f"Expected {values} for {pattern} in {path}, found {matches}")


def _denominator(path, keys):
    text = _log(path)
    rows = re.findall(r"Log-like per frame for utterance (\S+) is \S+ over (\d+) frames\.", text)
    failed = re.findall(r"Not producing output for utterance (\S+) since no final-state", text)
    successes = {key for key, _ in rows}
    if not rows or len(rows) + len(failed) != len(keys) or successes.union(failed) != keys:
        raise ValueError(f"Missing, foreign or repeated denominator IDs in {path}")
    _expect(text, path, r"Done (\d+) utterances, failed for (\d+)", len(rows), len(failed))
    frames = sum(int(n) for _, n in rows)
    if any(int(n) == 0 for _, n in rows):
        raise ValueError(f"Invalid denominator frame count in {path}")
    return failed, frames


def _accumulator(path, count, failures, frames):
    text = _log(path)
    _expect(
        text, path, r"Done (\d+) lattices with errors on (\d+), #frames is (\d+)", count, 0, frames
    )
    # gmm-acc-stats2 scans the entire feature shard, including clips for which
    # no denominator was produced. The lattice reader sees only successful clips.
    _expect(text, path, r"Done (\d+) files, (\d+) had errors\.", count, failures)
    _expect(text, path, r"Done adding (\d+) posteriors;\s+(\d+) with errors\.", count, 0)


def audit(work):
    """Cross-check individual denominator IDs and per-job counts for all updates."""
    work = Path(work)
    mmi = work / "exp/mmi"
    train, logs = mmi / "train", mmi / "log"
    jobs = int((mmi / "num_jobs").read_text())
    if jobs < 1 or int((mmi / "den/num_jobs").read_text()) != jobs:
        raise ValueError("Inconsistent denominator job count")
    keys = _keys(train / "feats.scp")
    if keys != _keys(work / "data/train/feats.scp") or keys != _keys(train / "text"):
        raise ValueError("MMI and training partitions disagree")
    remaining, failed, frames = keys.copy(), [], 0
    for j in range(1, jobs + 1):
        shard = _keys(train / f"split{jobs}/{j}/feats.scp")
        if not shard <= remaining:
            raise ValueError(f"Foreign or repeated training ID in shard {j}")
        remaining -= shard
        omitted, n = _denominator(mmi / f"den/log/decode_den.{j}.log", shard)
        failed.extend(omitted)
        frames += n
        for step in range(UPDATES):
            _accumulator(logs / f"acc.{step}.{j}.log", len(shard) - len(omitted), len(omitted), n)
    if remaining:
        raise ValueError("Incomplete MMI shards")
    if len(list(logs.glob("update.*.log"))) != UPDATES:
        raise ValueError("Unexpected MMI update count")
    for step in range(UPDATES):
        path = logs / f"update.{step}.log"
        if re.findall(r"Written model to exp/mmi/(\d+)\.mdl", _log(path)) != [str(step + 1)]:
            raise ValueError(f"Unexpected output model in {path}")
    return {
        "jobs": jobs,
        "aligned": len(keys),
        "used": len(keys) - len(failed),
        "frames": frames,
        "failed": sorted(failed),
        "updates": UPDATES,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    print(json.dumps(audit(parser.parse_args().work), indent=2))
