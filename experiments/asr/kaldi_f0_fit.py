"""Rebuild the 2,116-byte Mandarin duration preset from existing AISHELL-1 SAT training files.

Run python -m experiments.asr.kaldi_f0_fit tone.bin after the context SAT fit.
Only the train split, its forced alignments and its pronunciation graph are used.
"""

import argparse
import gzip
import math
import subprocess
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import kaldi_f0 as f0
from . import kaldi_independent as ki
from . import kaldi_setup, small_mmi

KEYS = "e36543b0e2701cd623cbdb119e1bce1f9d57169610ee74aa65ead276778c0e94"
PRESET = "a613aff23c0b5f9dcac03ebef6a82040caee77c792d42e853bdf873453e0bbb1"


def _draw(groups, people, n, used):
    """Take n distinct prompts per speaker and duration tercile."""
    out = {}
    for speaker in people:
        pool = sorted(groups[speaker])
        m = len(pool)
        for i in range(3):
            remaining = n
            for _, _, key, text in sorted(
                pool[i * m // 3 : (i + 1) * m // 3], key=lambda item: item[1]
            ):
                if text in used:
                    continue
                out[key] = text
                used.add(text)
                remaining -= 1
                if not remaining:
                    break
            if remaining:
                raise ValueError("Incomplete duration stratum")
    return out


def select(train):
    """Reconstruct the exclusions and 113 template speakers without a saved manifest."""
    if sha256((train / "text").read_bytes()).hexdigest() != small_mmi.ZH_TEXT:
        raise ValueError("Unexpected AISHELL train text")
    speakers = ki._table(train / "utt2spk")
    durations = ki._table(train / "utt2dur")
    pool = {}
    for key, words in ki._table(train / "text").items():
        text = "".join(words.split())
        if int.from_bytes(sha256(text.encode()).digest()[:4], "little") % 10 >= 3:
            pool[key] = text

    def old(k):
        return sha256(b"aishell-isolated-r4-v1\0" + k.encode()).digest()

    def rank(k):
        return sha256(b"r4-pitch-calibration-v1\0" + k.encode()).digest()

    # First reproduce the earlier 2,034-recording calibration set and reject
    # every prompt containing a complete earlier sentence, even as a substring.
    groups = defaultdict(list)
    for k, s in pool.items():
        groups[speakers[k]].append((float(durations[k]), old(k), k, s))
    used = set()
    _draw(groups, sorted(groups, key=old), 2, used)
    width = min(4, min(map(len, used)))
    index = defaultdict(list)
    for s in used:
        index[s[:width]].append(s)
    patterns = {k: tuple(v) for k, v in index.items()}
    groups.clear()
    for k, s in pool.items():
        if k.encode() in small_mmi.ZH_MISSING:
            continue
        if any(
            s.startswith(patterns.get(s[i : i + width], ()), i) for i in range(len(s) - width + 1)
        ):
            continue
        groups[speakers[k]].append((float(durations[k]), rank(k), k, s))
    cohort = sorted(groups, key=lambda s: rank("group-" + s))[::3]
    chosen = _draw(groups, cohort, 8, used)
    keys = sorted(chosen, key=lambda k: rank("anonymous-" + k))
    if len(keys) != 2712 or sha256("".join(k + "\n" for k in keys).encode()).hexdigest() != KEYS:
        raise ValueError("Changed prototype recordings or ordering")
    return {k: chosen[k] for k in keys}


def _inputs(train, sat, tools, tmp, chosen):
    feats = ki._table(train / "feats.scp")
    for k in chosen:
        name, offset = feats[k].rsplit(":", 1)
        if not (Path(name).is_absolute() and Path(name).is_file() and offset.isdecimal()):
            raise ValueError("Expected local training features")
    ki._write(tmp / "input", {k: feats[k] for k in chosen})
    subprocess.run(
        [
            tools / "copy-feats",
            "--compress=false",
            f"scp:{tmp}/input",
            f"ark,scp:{tmp}/raw,{tmp}/index",
        ],
        check=True,
    )
    rows = {}
    for j in range(1, int((sat / "num_jobs").read_text()) + 1):
        with gzip.open(sat / f"ali.{j}.gz") as f:
            data = subprocess.check_output(
                [tools / "copy-int-vector", "ark:-", "ark,t:-"], input=f.read()
            )
        for line in data.splitlines():
            key = line.split(None, 1)[0].decode()
            if key in chosen:
                if key in rows:
                    raise ValueError("Repeated SAT alignment")
                rows[key] = line
    if rows.keys() != chosen.keys():
        raise ValueError("Missing SAT alignment")
    subprocess.run(
        [
            tools / "ali-to-phones",
            "--write-lengths=true",
            sat / "final.mdl",
            "ark:-",
            f"ark,t:{tmp}/phones",
        ],
        input=b"\n".join(rows.values()) + b"\n",
        check=True,
    )
    return ki._table(tmp / "index"), ki._table(tmp / "phones")


def _samples(chosen, feats, phones, lang):
    table = f0.dictionary(lang)
    vocab = {
        word: int(k) for word, k in map(str.split, (lang / "words.txt").read_text().splitlines())
    }
    for k, text in chosen.items():
        words = [vocab[c] for c in text]
        values = f0.matrix(feats[k])
        spans = f0.bounds(words, phones[k], table, len(values))
        pitch = f0.normalize(values, spans)
        median = np.median([e - s for s, e, _ in spans])
        tones = [int(table[1][w][-1][-1]) for w in words]
        for i, span in enumerate(spans):
            obs = f0.measure(pitch, span)
            if obs is None or obs[2] < 0.55:
                continue
            left = tones[i - 1] if i and span[2] < 5 else 0
            right = tones[i + 1] if i + 1 < len(words) and spans[i + 1][2] < 5 else 0
            tone = f0.surface(vocab, words[i - 1] if left else 0, words[i], tones[i], right)
            duration = max(-1.0, min(1.0, math.log((obs[1] + 1) / (median + 1))))
            yield left, tone, right, *obs[0], duration


def estimate(rows):
    """Tone means, two smoothed context tables, and a pooled precision matrix."""
    if rows.ndim != 2 or rows.shape[1] != 9 or not np.isfinite(rows).all():
        raise ValueError("Expected finite tone triples and six observations")
    if not np.isin(rows[:, :3], np.arange(6)).all():
        raise ValueError("Expected integer tone IDs from 0 to 5")
    left, tone, right = rows[:, :3].astype("i4").T
    x = np.ascontiguousarray(rows[:, 3:])
    if set(tone) != {1, 2, 3, 4, 5}:
        raise ValueError("Invalid or incomplete tone observations")
    mu = np.zeros((6, 6))
    context = np.zeros((2, 6, 6, 6))
    for t in range(1, 6):
        mu[t] = x[tone == t].mean(0)
    residual = x - mu[tone]
    for side, neighbor in enumerate((left, right)):
        for t in range(1, 6):
            for v in range(6):
                group = residual[(tone == t) & (neighbor == v)]
                context[side, t, v] = group.sum(0) / (len(group) + 100)
    z = residual - context[0, tone, left] - context[1, tone, right]
    cov = np.einsum("ij,ik->jk", z, z) / len(z)
    precision = np.linalg.inv(0.9 * cov + 0.1 * np.diag(np.diag(cov)) + 0.005 * np.eye(6))
    return b"".join(v.astype("<f4").tobytes() for v in (mu, context, precision))


def build(base):
    root = Path(base).resolve() / "context/zh"
    train, sat, lang = root / "data/train", root / "exp/sat", root / "data/lang_dense"
    if (sat / "phones.txt").read_bytes() != (lang / "phones.txt").read_bytes():
        raise ValueError("SAT and lexicon phone IDs differ")
    chosen = select(train)
    with TemporaryDirectory() as d:
        feats, phones = _inputs(train, sat, root.parents[1] / "env/bin", Path(d), chosen)
        data = np.array(list(_samples(chosen, feats, phones, lang)))
    blob = f0.header(lang) + estimate(data)
    print(
        "recordings", len(chosen), "retained finals", len(data), "sha256", sha256(blob).hexdigest()
    )
    if sha256(blob).hexdigest() != PRESET:
        raise ValueError("Different input features, alignments, graph or numerical build")
    return blob


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--base", type=Path, default=kaldi_setup.BASE)
    args = parser.parse_args()
    payload = build(args.base)
    with args.output.open("xb") as out:
        out.write(payload)
