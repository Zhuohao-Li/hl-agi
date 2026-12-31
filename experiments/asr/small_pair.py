"""Allocate GMM precision from training alignments. Never needed at inference."""

import gzip
import subprocess

import numpy as np

from . import small_acoustic as c
from . import small_centroids as base


def _frequencies(values, counts):
    x = np.asarray(values, dtype="f8")
    if x.shape != counts.shape or not np.all(np.isfinite(x) & (x >= 0)) or x.max() == 0:
        raise ValueError("Expected one nonnegative training count per PDF")
    return x.clip(min=1000)


def allocation(counts, occupancy, boundaries):
    """Correct mixture-count estimates with frame and optional boundary counts."""
    if occupancy is None:
        if boundaries is not None:
            raise ValueError("Boundary counts require training frame counts")
        return None
    frames = _frequencies(occupancy, counts)
    density = np.log(frames / counts.astype("f8") ** 4)
    gain = (0.9 * (density - density.mean())).clip(-2, 2)
    if boundaries is not None:
        # A brief state exposes more alternatives per frame than a long silence.
        ratio = np.log(_frequencies(boundaries, counts) / frames)
        gain += 0.5 * (ratio - ratio.mean()).clip(-1, 1)
    return np.rint(16 * gain).astype("i1")


def share(first, second, weights, counts, fraction):
    """Move the SAT quantization target toward the residual unexplained by SAT."""
    if type(fraction) not in (float, int) or not 0 <= fraction <= 1:
        raise ValueError("Expected a shared residual fraction in [0, 1]")
    if not fraction:
        return first
    raw = first.astype("f8")
    _, coef = base._predict(raw, weights, counts, target=second)
    coarse = np.rint(coef.astype("f8") / 4).astype("i4") * 4
    prediction, _ = base._predict(raw, weights, counts, coef=coarse)
    delta = second - prediction
    # Transfer the mean residual in local standard deviation units.
    ratio = np.exp(0.5 * (second[1] - first[1])).clip(0.4, 2)
    delta[0] *= ratio
    return first + fraction * delta


def _add_counts(rows, stats, remaining=None):
    frames, boundaries = stats
    if not rows:
        raise ValueError("Empty PDF alignments")
    for line in rows.splitlines():
        key, data = line.split(maxsplit=1)
        ids = np.asarray(data.split(), dtype="i4")
        if not len(ids) or ids.min() < 0 or ids.max() >= len(frames):
            raise ValueError("Invalid PDF alignment")
        if remaining is not None and remaining.pop(key, None) != len(ids):
            raise ValueError("Unexpected, repeated or truncated PDF alignment")
        frames += np.bincount(ids, minlength=len(frames))
        # Count each side of a boundary only when both states span two frames.
        same = ids[:-1] == ids[1:]
        cut = np.flatnonzero(same[:-2] & ~same[1:-1] & same[2:]) + 2
        both = np.concatenate((ids[cut - 1], ids[cut]))
        boundaries += np.bincount(both, minlength=len(frames))


def _lengths(train, tools):
    counts = train / "utt2num_frames"
    features = train / "feats.scp"
    rows = (
        counts.read_bytes()
        if counts.is_file()
        else subprocess.check_output([tools / "feat-to-len", f"scp:{features}", "ark,t:-"])
    )
    lengths = {}
    for row in rows.splitlines():
        key, n = row.split()
        if key in lengths or int(n) < 1:
            raise ValueError("Invalid training frame count")
        lengths[key] = int(n)
    keys = [row.split(maxsplit=1)[0] for row in features.read_bytes().splitlines()]
    if not keys or len(keys) != len(lengths) or set(keys) != lengths.keys():
        raise ValueError("Training frame counts disagree with feature keys")
    return lengths


def training_counts(sat, tools, *, missing=None):
    """Return PDF frame and boundary counts for a completed training run."""
    jobs = int((sat / "num_jobs").read_text())
    if jobs < 1:
        raise ValueError("Missing training alignments")
    remaining = _lengths(sat.parents[1] / "data/train", tools)
    for key, length in (missing or {}).items():
        if remaining.pop(key, None) != length:
            raise ValueError("Unexpected SAT exclusion")
    model = sat / "final.mdl"
    header = model.read_bytes().split(c._PDF, 1)[0]
    stats = np.zeros((2, c._shape(header)[1]), "i8")
    for job in range(1, jobs + 1):
        with gzip.open(sat / f"ali.{job}.gz") as f:
            rows = subprocess.check_output(
                [tools / "ali-to-pdf", model, "ark:-", "ark,t:-"], input=f.read()
            )
        _add_counts(rows, stats, remaining)
    if remaining:
        raise ValueError("Incomplete PDF alignments")
    return stats
