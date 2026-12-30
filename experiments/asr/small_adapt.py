"""A compact basis for unsupervised adaptation to a single recording.

The training SAT recipe has already estimated an affine transform per speaker.
Keep the dominant directions away from identity. For a short recording, Kaldi
can then fit a few coefficients from first-pass posteriors instead of estimating
all 1,640 affine coefficients or skipping the update entirely.
"""

import struct

import numpy as np

_DIM, _RANK = 40, 80
_WIDTH = _DIM * (_DIM + 1)
_MATRIX = b"\0BFM " + struct.pack("<BIBI", 4, _DIM, 4, _DIM + 1)
_SCALED = b"FML1"


def _transforms(sat):
    """Read the pinned recipe's little-endian float archives, once per speaker."""
    count = int((sat / "num_jobs").read_text())
    seen = set()
    for job in range(1, count + 1):
        data = (sat / f"trans.{job}").read_bytes()
        if not data:
            raise ValueError("Empty training transform shard")
        offset = 0
        while offset < len(data):
            end = data.index(b" ", offset)
            key = data[offset:end]
            if not key or key in seen or not data.startswith(_MATRIX, end + 1):
                raise ValueError("Invalid or duplicate training transform")
            seen.add(key)
            offset = end + 1 + len(_MATRIX)
            yield np.frombuffer(data, "<f4", _WIDTH, offset)
            offset += 4 * _WIDTH


def pack(sat):
    """Fit only on train-time speaker transforms. Store no speaker identities."""
    rows = list(_transforms(sat))
    if len(rows) < _RANK or not np.isfinite(rows).all():
        raise ValueError("Need finite transforms from enough training speakers")
    # The Kaldi estimator starts at identity, not at the population mean.
    delta = np.asarray(rows) - np.eye(_DIM, _DIM + 1).ravel()
    _, values, vectors = np.linalg.svd(delta, full_matrices=False)
    if values[_RANK - 1] <= values[0] * 1e-10:
        raise ValueError("Insufficient speaker variation")
    return encode(vectors[:_RANK], unit_norm=True)


def encode(directions, *, unit_norm=False):
    """Use one signed byte per coefficient. Store scales for non-Euclidean bases."""
    if directions.shape != (_RANK, _WIDTH) or not np.isfinite(directions).all():
        raise ValueError("Invalid speaker directions")
    # Resolve arbitrary signs and use each vector's full int8 range.
    columns = np.argmax(np.abs(directions), axis=1)
    peaks = directions[np.arange(_RANK), columns]
    scales = (np.abs(peaks) / 127).astype("<f4")
    if not np.all(np.isfinite(scales) & (scales > 0)):
        raise ValueError("Invalid speaker basis scales")
    prefix = b"" if unit_norm else _SCALED + scales.tobytes()
    return prefix + np.rint(127 * directions / peaks[:, None]).astype("i1").tobytes()


def unpack(data, path):
    """Write Kaldi's basis-fMLLR text format alongside its matching graph."""
    scales = None
    size = _RANK * _WIDTH
    if len(data) == len(_SCALED) + 4 * _RANK + size and data.startswith(_SCALED):
        scales = np.frombuffer(data, "<f4", _RANK, len(_SCALED))
        if not np.all(np.isfinite(scales) & (scales > 0)):
            raise ValueError("Invalid speaker basis scales")
        data = data[-size:]
    elif len(data) != size:
        raise ValueError("Wrong speaker basis size")
    directions = np.frombuffer(data, "i1").astype(float).reshape(_RANK, _WIDTH)
    if np.any(directions.max(axis=1) != 127) or directions.min() < -127:
        raise ValueError("Invalid speaker basis quantization")
    if scales is None:
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    else:
        directions *= scales[:, None]
    with path.open("w", encoding="ascii") as f:
        print("<BASISFMLLRPARAM> <NUMBASIS>", _RANK, "<BASIS>", file=f)
        for matrix in directions.reshape(_RANK, _DIM, _DIM + 1):
            print("[", file=f)
            np.savetxt(f, matrix, fmt="%.8g")
            print("]", file=f)
        print("</BASISFMLLRPARAM>", file=f)


def recipe(text, *, repeat=False):
    """Fit one direction per five speech frames, optionally refining the second fit."""
    marker = " --fmllr-update-type=$fmllr_update_type"
    options = " --size-scale=0.2 --fmllr-min-count=60"
    speaker = "--spk2utt=ark:$sdata/JOB/spk2utt $adapt_model"
    for old, new, count in (
        ("gmm-est-fmllr-gpost" + marker, "gmm-est-basis-fmllr-gpost" + options, 1),
        ("gmm-est-fmllr" + marker, "gmm-est-basis-fmllr" + options, 1),
        (speaker, speaker + ' "$graphdir/basis.mat"', 2),
    ):
        if text.count(old) != count:
            raise ValueError("Unexpected Kaldi fMLLR recipe")
        text = text.replace(old, new)
    return _refine(text) if repeat else text


def _refine(text):
    """Rescore the original state lattices with the current fit before one more update."""
    job = "  $cmd --max-jobs-run $max_fmllr_jobs JOB=1:$nj $dir/log/fmllr_pass2.JOB.log"
    raw = '"ark:gunzip -c $dir/lat.tmp.JOB.gz|"'
    prune = "lattice-determinize-pruned$thread_string"
    pre, out, bridge = "ark:$dir/pre_trans.JOB", "ark:$dir/trans.JOB", "ark:$dir/trans_tmp.mid.JOB"
    if text.count(job) != 1 or text.count("pass1feats=") != 1:
        raise ValueError("Unexpected Kaldi adaptation recipe")
    start = text.index(job)
    end = text.index("\nfi", start)
    second = text[start:end]
    features = text[text.index("pass1feats=") :].splitlines()[0]
    if features.count(pre) != 1 or any(
        second.count(key) != 1 for key in (raw, prune, pre, out, '"$pass1feats"')
    ):
        raise ValueError("Unexpected Kaldi adaptation recipe")
    # The original script removes trans_tmp.* at exit. Keep each cumulative map
    # separate from the new residual. Both stages still use the adaptation model.
    third = second.replace("fmllr_pass2", "fmllr_pass3").replace(pre, bridge)
    refresh = f'gmm-rescore-lattice $adapt_model {raw} "$pass1feats" ark:- \\| '
    third = third.replace(raw, "ark:-").replace(prune, refresh + prune)
    stages = (second.replace(out, bridge), features.replace(pre, bridge), third)
    return text[:start] + "\n".join(stages) + text[end:]
