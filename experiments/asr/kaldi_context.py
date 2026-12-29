"""Rerank Mandarin SAT lattice paths by phrase coverage in AISHELL training text."""

import math
import re
import subprocess
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from . import kaldi_score, mandarin_text
from .speech import tokens

_EXTRACT = """
source ./path.sh >&2 || exit 1
set -o pipefail
scale=$1
out=$2
shift 2
gzip -dc "$@" |
    lattice-to-nbest --acoustic-scale="$scale" --n=50 ark:- ark:- |
    nbest-to-linear ark:- ark:/dev/null "ark,t:$out/ids" "ark,t:$out/lm" "ark,t:$out/ac"
"""


def _costs(path):
    scores = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            key, value = line.split()
            cost = float(value)
            if key in scores or not math.isfinite(cost):
                raise ValueError("Expected one finite cost per path")
            scores[key] = cost
    return scores


def _paths(root, split, graph, scale, lmwt):
    directory = Path("exp/sat") / f"decode_{graph}_{split}"
    jobs = int((root / directory / "num_jobs").read_text())
    if jobs < 1:
        raise ValueError("Expected at least one lattice shard")
    shards = [directory / f"lat.{j}.gz" for j in range(1, jobs + 1)]
    with TemporaryDirectory() as tmp:
        subprocess.run(["bash", "-c", _EXTRACT, "nbest", scale, tmp, *shards], cwd=root, check=True)
        table = root / "data" / f"lang_{graph}" / "words.txt"
        if graph == "direct":
            table = root / "exp/sat/graph_direct/words.txt"
        paths = kaldi_score.transcripts(table, Path(tmp) / "ids", characters=True)
        lm = _costs(Path(tmp) / "lm")
        ac = _costs(Path(tmp) / "ac")
    if not paths.keys() == lm.keys() == ac.keys():
        raise ValueError("Inconsistent N-best path IDs")
    groups = defaultdict(list)
    for key, chars in paths.items():
        utterance, _, rank = key.rpartition("-")
        if not utterance or not rank.isdecimal() or not 1 <= int(rank) <= 50:
            raise ValueError(f"Invalid N-best key {key}")
        groups[utterance].append((lm[key] + ac[key] / lmwt, chars))
    for utterance, rows in groups.items():
        # Graph costs have different offsets. Compare only excess cost over
        # this graph's best path for the same recording.
        anchor = min(cost for cost, _ in rows)
        for cost, chars in rows:
            # Keep <unk> as one output token and block matches across it.
            text = "".join(c if len(c) == 1 else "\0" for c in chars)
            yield utterance, cost - anchor, text, chars


def _spans(text, width):
    for i in range(len(text) - width + 1):
        yield text[i : i + width]


def _seen(candidates):
    # Intersect with requested spans to avoid retaining the full training index.
    corpus = ["".join(tokens(t, "zh")) for t in mandarin_text.sentences()]
    seen = set()
    for width in range(2, 7):
        wanted = {w for text in candidates for w in _spans(text, width)}
        seen.update(w for line in corpus for w in _spans(line, width) if w in wanted)
    return seen


def _support(text, seen):
    """Each position votes once, for its longest matching span minus one."""
    covered = [0] * len(text)
    for width in range(2, 7):
        for i, span in enumerate(_spans(text, width)):
            if span in seen:
                covered[i : i + width] = [width - 1] * width
    return sum(covered)


def predict(root: Path, split: str) -> dict[str, list[str]]:
    """Use the two decoded lattice sets without opening any evaluation transcripts."""
    if not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*", split):
        raise ValueError("Expected a simple Kaldi split name")
    # Keep the extraction scales and exact reweighting used on development audio.
    paths = list(_paths(Path(root), split, "words", "0.0666667", 15))
    paths.extend(_paths(Path(root), split, "dense", "0.083333", 12))
    seen = _seen({text for _, _, text, _ in paths})
    best, result = {}, {}
    for utterance, cost, text, chars in paths:
        score = cost - 0.25 * _support(text, seen)
        if score < best.get(utterance, math.inf):
            best[utterance] = score
            result[utterance] = chars
    return result
