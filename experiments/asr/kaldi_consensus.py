"""Word-level English consensus over independent Kaldi MBR posteriors."""

import math
import re
import subprocess
from pathlib import Path

from .kaldi_fusion import _SYSTEMS, _run
from .kaldi_score import _words

# A network maps each utterance to ordered word distributions. "" is a deletion.
type Network = dict[str, list[dict[str, float]]]
_GAP = {"": 1.0}


def _parse(data, words) -> Network:
    networks = {}
    for line in data.decode().splitlines():
        key, *columns = line.split("[")
        key = key.strip()
        if len(key.split()) != 1 or key in networks:
            raise ValueError("Invalid or duplicate utterance ID")
        networks[key] = []
        for text in columns:
            if not text.rstrip().endswith("]"):
                raise ValueError("Unterminated posterior column")
            values = text.rstrip()[:-1].split()
            column = {}
            for i, prob in zip(values[::2], values[1::2], strict=True):
                token, p = int(i), float(prob)
                if token not in words or not 0 <= p <= 1.0001:
                    raise ValueError("Invalid word ID or probability")
                word = words[token]
                column[word] = column.get(word, 0.0) + p
            if not math.isclose(sum(column.values()), 1.0, abs_tol=1e-4):
                raise ValueError("Invalid word posterior")
            # Kaldi includes inter-word gap positions. Skip near-certain gaps
            # before alignment but keep competing deletions in ambiguous slots.
            if column.get("", 0) < 0.95:
                networks[key].append(column)
    if not networks:
        raise ValueError("Empty posterior archive")
    return networks


def read(directory: Path, symbols: Path, lmwt: float) -> Network:
    """Read any ROOT/exp/MODEL/decode_* archive using its own graph word IDs."""
    directory = Path(directory).resolve()
    jobs = int((directory / "num_jobs").read_text())
    if jobs < 1 or not math.isfinite(lmwt) or lmwt <= 0:
        raise ValueError("Expected positive job count and acoustic divisor")
    shards = [directory / f"lat.{i}.gz" for i in range(1, jobs + 1)]
    result = _run(
        directory.parents[2],
        'ac=$1; shift; gzip -dc -- "$@" | '
        'lattice-mbr-decode --acoustic-scale="$ac" ark:- ark:/dev/null ark:/dev/null ark,t:-',
        str(1 / lmwt),
        *shards,
        stdout=subprocess.PIPE,
    )
    return _parse(result.stdout, _words(Path(symbols)))


def _align(left, right):
    # Expected edit cost for independent columns: 1 - P(the two words match).
    insert = [1 - col.get("", 0) for col in right]
    previous = [0.0]
    for cost in insert:
        previous.append(previous[-1] + cost)
    trace = [bytearray([2]) * len(previous)]
    for a in left:
        delete = 1 - a.get("", 0)
        row, steps = [previous[0] + delete], bytearray([1])
        for j, b in enumerate(right):
            mismatch = 1 - sum(p * b.get(word, 0) for word, p in a.items())
            costs = previous[j] + mismatch, previous[j + 1] + delete, row[-1] + insert[j]
            row.append(min(costs))
            steps.append(costs.index(row[-1]))
        previous = row
        trace.append(steps)

    output = []
    i, j = len(left), len(right)
    while i or j:
        move = trace[i][j]
        a, b = _GAP if move == 2 else left[i - 1], _GAP if move == 1 else right[j - 1]
        i -= move != 2
        j -= move != 1
        # Insert the left path's alternatives first for stable ties.
        column = {w: p / 2 for w, p in a.items()}
        for w, p in b.items():
            column[w] = column.get(w, 0) + p / 2
        output.append(column)
    return output[::-1]


def combine(a: Network, b: Network) -> Network:
    """Align utterances by ID and give each input half the posterior mass."""
    if a.keys() != b.keys():
        raise ValueError("Different utterance IDs")
    return {key: _align(seq, b[key]) for key, seq in a.items()}


def best(network: Network) -> dict[str, list[str]]:
    """Select the most probable label per column, dropping winning gaps."""
    return {k: [w for c in seq if (w := max(c, key=c.get))] for k, seq in network.items()}


def predict(root: Path, split: str, *, primary="full") -> dict[str, list[str]]:
    """Give one SAT system and the two VoxForge passes equal weight as families."""
    if primary not in ("full", "large_direct", "direct") or not re.fullmatch(r"[\w-]+", split):
        raise ValueError("Invalid primary graph or split")
    root = Path(root)

    def source(name):
        model, table, lmwt, _ = _SYSTEMS[name]
        return read(root / f"exp/{model}/decode_{name}_{split}", root / table, lmwt)

    return best(combine(source(primary), combine(source("vox"), source("adapt"))))
