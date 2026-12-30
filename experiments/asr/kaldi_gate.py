"""Keep the Mandarin first pass when fMLLR could not estimate a speaker transform."""

import re
import subprocess

import numpy as np

from . import kaldi_fusion, kaldi_score


def _adapted(text):
    result = {}
    if not text.rstrip().endswith("]"):
        raise ValueError("Missing or truncated fMLLR archive")
    for record in text.rstrip()[:-1].split("]"):
        key, data = record.split("[")
        key = key.strip()
        if not key or key in result:
            raise ValueError("Missing or repeated speaker key")
        rows = [line.split() for line in data.splitlines() if line.strip()]
        matrix = np.asarray(rows, dtype=float)
        if not rows or matrix.shape != (len(rows), len(rows) + 1) or not np.isfinite(matrix).all():
            raise ValueError("Invalid affine transform")
        result[key] = not np.array_equal(matrix, np.eye(*matrix.shape))
    return result


def by_utterance(root, split):
    """Return True for each utterance with a non-identity speaker transform."""
    if not re.fullmatch(r"[A-Za-z0-9_-]+", split):
        raise ValueError("Invalid split name")
    speakers = kaldi_score._keyed(root / "data" / split / "utt2spk")
    folder = root / "exp/sat" / f"decode_direct_{split}"
    jobs = int((folder / "num_jobs").read_text())
    command = 'set -e; for file in "$@"; do copy-matrix "ark:$file" ark,t:-; done'
    files = [folder / f"trans.{j + 1}" for j in range(jobs)]
    raw = kaldi_fusion._run(root, command, *files, stdout=subprocess.PIPE)
    active = _adapted(raw.stdout.decode())
    if set(active) != {s for (s,) in speakers.values()}:
        raise ValueError("Transform speakers do not match the utterance map")
    return {k: active[s] for k, (s,) in speakers.items()}


def predict(root, split):
    """Route by the actual transform, without an utterance-length threshold."""
    active = by_utterance(root, split)
    with kaldi_fusion.session(root, split) as engine:
        predictions = {}
        for applied in set(active.values()):
            source = kaldi_fusion.Source(root, "direct", 18, 1.5, first_pass=not applied)
            hyps = engine.blend({source: 1})
            if hyps.keys() != active.keys():
                raise ValueError("Lattices do not match the utterance map")
            predictions.update({k: hyps[k] for k, used in active.items() if used == applied})
        return predictions
