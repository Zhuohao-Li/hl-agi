"""Rerank Mandarin direct-graph lattices using the recorded pitch of each final.

Uses the pitch channels already in the 13 MFCC + 3 pitch feature archives.
The transition IDs in the lattice must belong to this acoustic model.
"""

import re
import subprocess
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import kaldi_context, kaldi_score

# Rough centers from the seed training alignments, rounded by hand. Rows
# correspond to tones 1..5. Columns are normalized log pitch in each third
# of the final and the mean warped voicing feature (more negative = voiced).
_TARGETS = np.array(
    [
        [0.10, 0.10, 0.10, -0.80],
        [-0.20, -0.20, -0.10, -0.65],
        [-0.15, -0.30, -0.25, -0.50],
        [0.10, -0.05, -0.10, -0.60],
        [-0.20, -0.25, -0.20, -0.50],
    ]
)

_EXTRACT = """
source ./path.sh >&2 || exit 1
set -eo pipefail
split=$1
out=$2
shift 2
select-feats 13-14 "scp:data/$split/feats.scp" "ark,t:$out/pitch"
gzip -dc -- "$@" |
    lattice-to-nbest --acoustic-scale=0.055555556 --n=50 ark:- ark:- |
    nbest-to-linear ark:- ark:- "ark,t:$out/ids" "ark,t:$out/lm" "ark,t:$out/ac" |
    ali-to-phones --write-lengths=true exp/sat/final.mdl ark:- "ark,t:$out/phones"
"""


def _costs(frames):
    """Zero-center each final's five alternatives so longer paths pay no fixed fee."""
    k = max(1, len(frames) // 3)
    pitch = frames[:, 1]
    first, last = pitch[:k].mean(), pitch[-k:].mean()
    middle = pitch[k:-k].mean() if len(frames) > 2 else pitch.mean()
    error = np.abs(_TARGETS - [first, middle, last, frames[:, 0].mean()])
    slope = np.abs((first - last) - (_TARGETS[:, 0] - _TARGETS[:, 2]))
    costs = np.minimum(error, 0.5).sum(axis=1) + slope
    return costs - costs.mean()


def _pitch(path):
    tracks = {}
    for block in path.read_text().split("]"):
        if not block.strip():
            continue
        key, data = block.split("[", 1)
        frames = np.fromstring(data.strip(), sep=" ").reshape(-1, 2)
        if key.strip() in tracks or not len(frames) or not np.isfinite(frames).all():
            raise ValueError("Invalid or repeated pitch track")
        tracks[key.strip()] = frames
    return tracks


def _rerank(root, folder):
    model = root / "exp/sat"
    names = {int(v): p for p, v in map(str.split, (model / "phones.txt").read_text().splitlines())}
    paths = kaldi_score.transcripts(
        model / "graph_direct/words.txt", folder / "ids", characters=True
    )
    lm, ac = (kaldi_context._costs(folder / name) for name in ("lm", "ac"))
    if not paths.keys() == lm.keys() == ac.keys():
        raise ValueError("Inconsistent N-best paths and costs")
    tracks = _pitch(folder / "pitch")

    @cache
    def costs(utt, start, end):
        return _costs(tracks[utt][start:end])

    best, output = {}, {}
    with (folder / "phones").open() as stream:
        for line in stream:
            key, sequence = line.split(maxsplit=1)
            utt, _, rank = key.rpartition("-")
            if key not in paths or not rank.isdecimal() or utt not in tracks:
                raise ValueError(f"Missing N-best utterance or rank for {key}")
            chars = paths.pop(key)
            score = lm[key] + ac[key] / 18
            position = 0
            for item in sequence.split(";"):
                phone, length = map(int, item.split())
                end = position + length
                if length <= 0 or end > len(tracks[utt]):
                    raise ValueError(f"Invalid alignment length for {key}")
                tone = names[phone][-1]
                if tone in "12345":
                    score += 2 * costs(utt, position, end)[int(tone) - 1]
                position = end
            if position != len(tracks[utt]):
                raise ValueError(f"Pitch and alignment length differ for {key}")
            if score < best.get(utt, np.inf):
                best[utt] = score
                output[utt] = chars
    if paths:
        raise ValueError("Missing N-best alignments")
    return output


def predict(root: Path, split: str) -> dict[str, list[str]]:
    """Return character tokens per Kaldi key without reading reference text."""
    if not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*", split):
        raise ValueError("Expected a simple Kaldi split name")
    root = Path(root)
    directory = Path("exp/sat") / f"decode_direct_{split}"
    jobs = int((root / directory / "num_jobs").read_text())
    if jobs < 1:
        raise ValueError("Expected at least one lattice shard")
    shards = [directory / f"lat.{j}.gz" for j in range(1, jobs + 1)]
    with TemporaryDirectory() as tmp:
        subprocess.run(["bash", "-c", _EXTRACT, "tone", split, tmp, *shards], cwd=root, check=True)
        return _rerank(root, Path(tmp))
