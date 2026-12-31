"""Check Mandarin tone candidates against a single recording's vowel contours."""

import hashlib
import math
import struct
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from experiments.asr import kaldi_charlm as lm
from experiments.asr import kaldi_fusion, kaldi_score
from experiments.asr.kaldi_syntax import parse_bins

NAME = "tone.bin"


def pronunciations(folder):
    labels = {
        int(i): name for name, i in map(str.split, (folder / "phones.txt").read_text().splitlines())
    }
    buf = (folder / "L_disambig.fst").read_bytes()
    if buf[8:14] != b"vector" or buf[18:26] != b"standard":
        raise ValueError("Expected vector/standard pronunciation graph")
    nodes = []
    p = 66
    while p < len(buf):
        (width,) = struct.unpack_from("<Q", buf, p + 4)
        p += 12
        arcs = struct.iter_unpack("<II4xI", buf[p : p + 16 * width])
        nodes.append(list(arcs))
        p += 16 * width
    if p != len(buf) or len(nodes) < 4:
        raise ValueError("Damaged pronunciation graph")
    result = {}
    for first, word, state in nodes[1]:
        path = [labels[first]]
        while state >= 4:
            label, _, target = nodes[state][0]
            if 4 <= target <= state:
                raise ValueError("Bad dictionary loop")
            path.append(labels[label])
            state = target
        phones = tuple(p for p in path if not p.startswith("#"))
        if phones and phones[-1][-1] in "12345":
            result.setdefault(word, set()).add(phones)
    return result


def dictionary(folder):
    names = {int(k): s for s, k in map(str.split, (folder / "phones.txt").read_text().splitlines())}
    variants = pronunciations(folder)
    return names, {w: next(iter(paths)) for w, paths in variants.items() if len(paths) == 1}


def matrix(offset):
    path, position = offset.rsplit(":", 1)
    with Path(path).open("rb") as f:
        f.seek(int(position))
        if f.read(6) != b"\0BFM \x04":
            raise ValueError("Expected uncompressed features")
        n, flag, m = struct.unpack("<iBi", f.read(9))
        if not (0 < n < 100000 and flag == 4 and m == 16):
            raise ValueError("Expected 13 MFCCs and 3 pitch features")
        values = np.frombuffer(f.read(4 * n * m), "<f4").reshape(n, m)[:, 13:15].astype("f8")
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite pitch features")
        return values


def bounds(sequence, alignment, table, frames):
    """Each Mandarin segment ends at its tone-bearing vowel phone."""
    names, lex = table
    out = []
    prefix = []
    frame = gap = 0
    for spec in alignment.split(";"):
        if not spec.strip():
            continue
        phone, d = map(int, spec.split())
        label = names[phone]
        if d <= 0:
            raise ValueError("Invalid phone duration")
        if label == "SIL":
            if prefix:
                raise ValueError("Silence interrupted a pronunciation")
            gap += d
        elif label == "SPN" or label[-1] in "12345":
            if len(out) >= len(sequence) or lex.get(sequence[len(out)], ("SPN",)) != (
                *prefix,
                label,
            ):
                raise ValueError("Predicted words and aligned phones disagree")
            out.append((frame, frame + d, gap))
            gap = 0
            prefix = []
        else:
            prefix.append(label)
        frame += d
    if len(out) != len(sequence) or frame != frames or prefix:
        raise ValueError("Incomplete predicted alignment")
    return out


def base(label):
    return (*label[:-1], label[-1][:-1])


def associate(leader, path, lex):
    """Map one-best intervals to the MBR output by monotone, syllable-aware alignment."""
    if leader == path:
        return dict(enumerate(range(len(path))))
    m, n = len(leader), len(path)
    costs = [list(range(n + 1))]
    matched = {}
    for i, x in enumerate(leader, 1):
        line = [i]
        for j, y in enumerate(path, 1):
            same = x in lex and y in lex and base(lex[x]) == base(lex[y])
            sub = 0 if x == y else 0.125 if same else 1.25
            line.append(min(costs[-1][j] + 1, line[-1] + 1, costs[-1][j - 1] + sub))
        costs.append(line)
    i, j = m, n
    while i and j:
        if costs[i][j] == costs[i - 1][j] + 1:
            i -= 1
        elif costs[i][j] == costs[i][j - 1] + 1:
            j -= 1
        else:
            if costs[i][j] - costs[i - 1][j - 1] < 1:
                matched[i - 1] = j - 1
            i -= 1
            j -= 1
    return matched


def normalize(values, segments):
    """Kaldi supplies twice log pitch relative to a local 151-frame voiced mean."""
    pov = -values[:, 0]
    valid = np.zeros(len(values), dtype=bool)
    for start, end, _ in segments:
        valid[start:end] = pov[start:end] > 0.25
    if valid.sum() < 20:
        return None
    semitones = values[:, 1] * (6 / math.log(2))
    lo, mid, hi = np.percentile(semitones[valid], [16, 50, 84])
    scale = max(1.25, min(4.0, 0.5 * (hi - lo)))
    norm = (semitones - mid) / scale
    return norm, pov


def measure(pitch, segment):
    """Return five voiced F0 samples, duration, reliability and frame statistics."""
    if pitch is None:
        return None
    start, end, _ = segment
    scale, pov = pitch
    n = end - start
    if n < 5 or n > 80:
        return None
    weight = np.clip((pov[start:end] - 0.25) / 0.3, 0, 1)
    valid = np.flatnonzero(weight > 0)
    if len(valid) < 4 or len(valid) < 0.4 * n:
        return None
    y = scale[start:end][valid]
    if np.max(np.abs(y)) > 3.5 or np.any(np.abs(np.diff(y)) > 2.5):
        return None
    x = (valid + 0.5) / n
    coverage = x[-1] - x[0]
    if coverage < 0.4:
        return None
    weights = np.maximum(0, 1 - np.abs(x[None, :] - np.arange(0.1, 1, 0.2)[:, None]) / 0.3)
    weights *= weight[valid]
    total = weights.sum(axis=1)
    smooth = np.interp(np.arange(0.1, 1, 0.2), x, y)
    np.divide(np.einsum("ij,j->i", weights, y), total, out=smooth, where=total > 0.01)
    confidence = min(1.0, len(valid) / 10, coverage / 0.75, weight.mean() / 0.55)
    return smooth, n, confidence, len(valid), coverage


def surface(vocab, a, w, t, u):
    """Apply local sandhi only when there is no intervening pause."""
    if t == u == 3 or (w == vocab["不"] and u == 4):
        return 2
    if w == vocab["一"] and a != vocab["第"] and 1 <= u <= 4:
        return 2 if u == 4 else 4
    return t


def scores(parameters, x, a, b):
    mu, ctx, precision = parameters
    expected = mu if ctx is None else mu + ctx[0, :, a] + ctx[1, :, b]
    diff = expected - x
    return -0.5 * np.einsum("ij,jk,ik->i", diff, precision, diff)


def contexts(seq, mapping, segments, lex):
    current = [int(lex[w][-1][-1]) if w in lex else 0 for w in seq]
    left = [0] * len(seq)
    right = [0] * len(seq)
    for i, pos in mapping.items():
        if i and pos and mapping.get(i - 1) == pos - 1 and segments[pos][2] < 5:
            left[i] = current[i - 1]
            right[i - 1] = current[i]
    return list(zip(left, current, right, strict=True))


def header(lang):
    return b"F0M1" + b"".join(
        hashlib.sha256((lang / name).read_bytes()).digest()
        for name in ("words.txt", "phones.txt", "L_disambig.fst")
    )


def parameters(lang, asset):
    raw = Path(asset).read_bytes()
    tag = header(lang)
    if not raw.startswith(tag) or len(raw) != len(tag) + 2016:
        raise ValueError("Wrong tone statistics, vocabulary or pronunciations")
    a = np.frombuffer(raw, "<f4", offset=len(tag))
    if not np.isfinite(a).all():
        raise ValueError("Nonfinite tone statistics")
    return a[:36].reshape(6, 6), a[36:-36].reshape(2, 6, 6, 6), a[-36:].reshape(6, 6)


def rerank(vocab, table, model, bins, path, alignment, frames):
    # Alignments come from the best path of this very lattice.
    lex = table[1]
    seg = bounds(path, alignment, table, len(frames))
    columns = [col for col in bins if col[0][0]]
    seq = [col[0][0] for col in columns]
    pitch = normalize(frames, seg)
    if pitch is None or not seq or not seg:
        return seq
    median = np.median([e - s for s, e, _ in seg])
    mapping = associate(seq, path, lex)
    neighbors = contexts(seq, mapping, seg, lex)
    out = list(seq)
    for i, pos in mapping.items():
        row = columns[i]
        w, p0 = row[0]
        if w not in lex or len(row) < 2 or p0 <= 0 or row[1][1] < p0 / 8:
            continue
        obs = measure(pitch, seg[pos])
        if obs is None or obs[1] < 7 or obs[2] < 0.5 or obs[3] < 5:
            continue
        curve, n, q, _, _ = obs
        a, t, b = neighbors[i]
        previous = seq[i - 1] if a else 0
        sample = np.array([*curve, max(-1.0, min(1.0, math.log((n + 1) / (median + 1))))])
        values = scores(model, sample, a, b)
        prior = q * float(values[surface(vocab, previous, w, t, b)])
        best = 0.0
        for y, p in row[1:8]:
            if p < p0 / 8 or y not in lex or lex[w] == lex[y] or base(lex[w]) != base(lex[y]):
                continue
            tone = int(lex[y][-1][-1])
            diff = q * float(values[surface(vocab, previous, y, tone, b)]) - prior
            score = float(np.log(p / p0)) + 0.4375 * max(-4.0, min(4.0, diff))
            if score > best:
                best = score
                out[i] = y
    return out


def _read(root, folder, asset):
    lang = root / lm.OLD
    vocab = lm._vocabulary(root)
    table = dictionary(lang)
    stats = parameters(lang, asset)
    words = kaldi_score._words(root / lm.WORDS)
    plain = kaldi_score.transcripts(root / lm.WORDS, folder / "best", characters=True)
    align = kaldi_score._keyed(folder / "phones")
    paths = kaldi_score._keyed(folder / "path")
    features = kaldi_score._keyed(folder / "index")
    if not (plain.keys() == align.keys() == paths.keys() == features.keys()):
        raise ValueError("Missing Mandarin alignment or feature record")
    corrected = {}
    with (folder / "post").open() as stream:
        for line in stream:
            key, bins = parse_bins(line)
            if key in corrected or [words[row[0][0]] for row in bins if row[0][0]] != plain.get(
                key
            ):
                raise ValueError("Mismatched Mandarin posterior")
            (entry,) = features[key]
            if Path(entry.rsplit(":", 1)[0]) != folder / "expanded":
                raise ValueError("Unexpected Mandarin feature archive")
            output = rerank(
                vocab,
                table,
                stats,
                bins,
                list(map(int, paths[key])),
                " ".join(align[key]),
                matrix(entry),
            )
            corrected[key] = [words[w] for w in output]
    if plain.keys() != corrected.keys():
        raise ValueError("Missing Mandarin confidence record")
    return plain, corrected


def decode(root, split, archive, asset, *, compare=False):
    """For the adapted branch of the compact single-tree Mandarin recognizer."""
    root = Path(root).resolve()
    if lm._scale(root) != 15 or Path(split).name != split or split in ("", ".", ".."):
        raise ValueError("Tone evidence requires an adapted Mandarin pass")
    with TemporaryDirectory() as d:
        folder = Path(d).resolve()
        kaldi_fusion._run(
            root,
            """
set -e
lattice-scale --acoustic-scale="$1" --lm-scale="$2" "ark:$3" "ark:$5/norm"
lattice-best-path "ark:$5/norm" "ark,t:$5/path" "ark:$5/align"
ali-to-phones --write-lengths=true exp/sat/final.mdl "ark:$5/align" "ark,t:$5/phones"
lattice-mbr-decode "ark:$5/norm" "ark,t:$5/best" ark:/dev/null "ark,t:$5/post"
copy-feats --compress=false "scp:$4" "ark,scp:$5/expanded,$5/index"
""",
            str(1 / 22.5),
            str(1 / 1.5),
            Path(archive).resolve(),
            root / "data" / split / "feats.scp",
            folder,
        )
        before, after = _read(root, folder, asset)
    return (before, after) if compare else after
