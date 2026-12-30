"""Estimate two small log-odds corrections from train-clean-360 speech.

The sample and the sealed search are checked separately. Each comparison
changes one bin of the same unedited consensus. The label is the sign of the
change in word edit distance. Ties make no contribution to the fit.
"""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from . import (
    kaldi_calibration,
    kaldi_clean_eval,
    kaldi_full,
    kaldi_margin,
    kaldi_rank_sample,
    kaldi_score,
    small_eval,
)
from .kaldi_calibration_fit import _distances

# The two supported training recipes build different tied-state trees. The
# calibration readers are held out of the deep 100h recipe only. Quantization
# and the alternative MMI/sMBR objectives preserve that tree.
TREE100 = "2eb1a83d822c2a079be9b2b011afba6d40be0faba9cfb8c464a5f725982ce723"


def estimate(x, y, mass, offset):
    """Six ridge-regularized Newton steps about the hand-written log odds."""
    if not len(x) or np.min(mass) <= 0:
        raise ValueError("Missing informative word or gap pairs")
    scale = np.sqrt(np.maximum(np.average(x * x, axis=0, weights=mass), 0.0001))
    design = x / scale
    beta = np.zeros(design.shape[1])
    ridge = 128.0
    for _ in range(6):
        value = offset + np.einsum("ij,j->i", design, beta)
        p = 1 / (1 + np.exp(-np.clip(value, -28, 28)))
        fisher = np.einsum("ij,ik,i->jk", design, design, mass * p * (1 - p))
        gradient = np.einsum("ij,i->j", design, mass * (y - p)) - ridge * beta
        step = np.linalg.solve(fisher + ridge * np.eye(len(beta)), gradient)
        beta += step
        if np.linalg.norm(step) < 1e-7:
            break
    return beta / scale


def fit(examples):
    """Return one row for replacements, another for additions and omissions."""
    weights = []
    for kind in (0, 1):
        rows = [row[1:] for row in examples if row[0] == kind]
        if not rows:
            raise ValueError("Missing informative word or gap pairs")
        weights.append(estimate(*(np.asarray(field) for field in zip(*rows, strict=True))))
    payload = kaldi_margin.MAGIC + np.asarray(weights, dtype="<f4").tobytes()
    kaldi_margin.decode(payload)
    return payload


def examples(engine, bins, reference):
    distance = _distances(reference)
    tokens = [row[0][0] for row in bins]
    cost = distance([w for w in tokens if w])
    for j, word, gap, features, offset in engine.pairs(bins):
        trial = tokens.copy()
        trial[j] = word
        change = cost - distance([w for w in trial if w])
        if change:
            row = bins[j]
            mass = row[0][1] + next(p for w, p in row[1:] if w == word)
            yield gap, features, int(change > 0), min(1.0, max(0.1, mass)), offset


def _source(sample):
    selected = [s for s in ("brief", "loo") if (sample / "data" / s).is_dir()]
    if len(selected) != 1:
        raise ValueError("Expected a single rank training split")
    split = selected[0]
    data = sample / "data" / split
    if any((data / name).exists() for name in ("text", "id_map.tsv")):
        raise ValueError("Keep references out of the search")
    kaldi_clean_eval.check_speakers(data, 1842 if split == "brief" else 3684)
    return data, split


def _teacher(base):
    model = base / small_eval.PRIMARY["en"]
    if small_eval._digest(model / "exp/sat/tree") != TREE100:
        raise ValueError("Use the 100h acoustic tree to hold out the calibration readers")
    lm = model / "data/lang_fourgram"
    if (lm / "margin.bin").exists() or not (lm / "syntax.bin").is_file():
        raise ValueError("Fit from the original syntax model without margin.bin")
    return model


def collect(base, sample, work):
    """Only the active SAT decisions can change. Keep SI predictions for scoring."""
    model = _teacher(base)
    lm = model / "data/lang_fourgram"
    data, split = _source(sample)
    models = {"primary": model}
    jobs = small_eval._read_search(work)["nj"]
    small_eval.verify_search(models, data, "en", split, work, jobs)
    bins = {}
    with small_eval.rescoring(models, data, "en", split, work) as tmp:
        hypothesis = kaldi_full.gated(tmp / "primary", split, capture_active=bins)
    references, ids = kaldi_rank_sample.references(sample, hypothesis)
    if not bins or not bins.keys() <= hypothesis.keys():
        raise ValueError("No matching speaker-adapted posteriors")

    books = model / "data/lang_books"
    words = kaldi_score._words(books / "words.txt")
    inv = {w: i for i, w in words.items()}
    syntax = kaldi_calibration._syntax(
        lm / "syntax.bin", books / "words.txt", kaldi_calibration._lm(lm / "G.carpa")
    )
    lex = kaldi_calibration._lex(books, words)
    engine = kaldi_margin.Margin(syntax, lex, kaldi_margin.MAGIC + bytes(8 * kaldi_margin.WIDTH))
    items = []
    for key in sorted(hypothesis):
        y = [inv.get(w, -1) for w in references[key]]
        h = [inv[w] for w in hypothesis[key]]
        decision = bins.get(key)
        if decision is not None and syntax.apply(decision) != h:
            raise ValueError("Mismatched calibration bins and transcript")
        pairs = list(examples(engine, decision, y)) if decision is not None else []
        items.append((ids[key], y, h, decision, pairs))
    return engine, items


def _fold(key):
    speaker = key.split("-")[0]
    return int(hashlib.sha256(("speaker:" + speaker).encode()).hexdigest(), 16) % 5


def cross_validate(engine, items):
    """A reader's short and long recordings must stay together in each fold."""
    if len({key for key, *_ in items}) != len(items):
        raise ValueError("Repeated calibration recording")
    folds = [_fold(item[0]) for item in items]
    all_pairs = [pair for item in items for pair in item[-1]]
    for omit in range(5):
        selected = [pair for i, item in enumerate(items) if folds[i] != omit for pair in item[-1]]
        scorer = kaldi_margin.Margin(engine.grammar, engine.lex, fit(selected))
        old = new = words = clips = 0
        for i, (_, y, h, bins, _) in enumerate(items):
            if folds[i] != omit:
                continue
            distance = _distances(y)
            old += distance(h)
            new += distance(scorer.apply(bins) if bins is not None else h)
            words += len(y)
            clips += 1
        print(f"fold {omit}  clips {clips}  words {words}  errors {old} -> {new}")
    return fit(all_pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--source", type=Path, nargs=2, metavar=("SAMPLE", "SEARCH"), action="append", required=True
    )
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--stage", choices=("decode", "fit", "both"), default="both")
    args = parser.parse_args()
    if len(args.source) > 2 or args.jobs < 1:
        parser.error("Use one or two training subsets and a positive job count")
    if args.stage != "decode" and args.output.exists():
        parser.error("Choose a new coefficient filename")
    model = _teacher(args.base)
    for name in (
        "exp/sat/final.mdl",
        "data/lang_fourgram/G.carpa",
        "data/lang_fourgram/syntax.bin",
    ):
        print(name, small_eval._digest(model / name))
    items = []
    for sample, work in args.source:
        if args.stage != "fit":
            data, split = _source(sample)
            small_eval._search(args.base, data, "en", split, work, args.jobs, "decode")
        if args.stage != "decode":
            engine, batch = collect(args.base, sample, work)
            items.extend(batch)
    if items:
        payload = cross_validate(engine, items)
        with args.output.open("xb") as f:
            f.write(payload)
        print(len(payload), hashlib.sha256(payload).hexdigest())


if __name__ == "__main__":
    main()
