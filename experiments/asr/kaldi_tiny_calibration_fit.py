"""Calibrate tiny English backoff using the two train-clean-360 clips per reader.

Run python -m experiments.asr.kaldi_tiny_calibration_fit BASE BRIEF SEARCH.
Use --jobs 2 to create the search first.
A frozen 100h search provides candidate lattices. Match it to the original class
grammar and tables. Collect only adapted SAT clips, the same subset as rerank.
The 17 published arc weights are fixed. Keep the final, utterance-level
expected edit risk feature in the solve only. No vocabulary rows are added.
"""

from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import kaldi_calibration as cal
from . import kaldi_calibration_fit as fit
from . import (
    kaldi_full,
    kaldi_gate,
    kaldi_margin_fit,
    kaldi_score,
    kaldi_tiny,
    small_eval,
)
from . import kaldi_rank_sample as sample


def _features(tiny, raw, lex):
    w = cal.WEIGHTS
    bos, eos, language = tiny.wrap(raw)
    group, rank = tiny.group, tiny.rank

    @lru_cache(65536)
    def arc(seq):
        lp, un, bi, tri, bo, _ = language(seq)
        original = raw[2](seq)[0]
        a, b = seq[-2:]
        u, v = group[a], group[b]
        left = int(tiny.left[rank[b], u])
        right = int(tiny.right[rank[a], v])
        special = (left + right) / 8
        tri_class = float(tiny.triple[group[seq[-3]], u, v]) if len(seq) >= 3 else 0.0
        first = original == un + bo
        second = not first and original == bi + bo
        common = bool(first and rank[a] and rank[b])
        correction = lp - 0.9 * (original + special) - 0.125 * bo * common
        side = 0 if b == eos else sum(x * y for x, y in zip(w[7:], lex(b), strict=True))
        baseline = (w[1] + w[2]) * lp + w[3] * un + w[4] * bi + w[5] * tri + w[6] * bo
        return (
            baseline + side,
            correction * first,
            correction * second,
            correction * (not first and not second),
            special,
            first,
            common,
            common * bo,
            tri_class,
        )

    def path(ids, graph, ac):
        seq = (bos, *ids, eos)
        terms = [arc(seq[max(0, j - 3) : j + 1]) for j in range(1, len(seq))]
        value = np.sum(terms, axis=0)
        value[0] += (2 / 3 + w[0]) * (graph + ac / 15) + w[1] * graph
        return value

    return path


def _system(paths, target, features):
    x = np.stack([features(*row) for row in paths])
    p = np.exp(x[:, 0].min() - x[:, 0])
    p /= p.sum()
    distances = np.zeros((len(p), len(p)))
    for j, (words, _, _) in enumerate(paths):
        distance = fit._distances(words)
        distances[j, :j] = distances[:j, j] = [distance(seq) for seq, _, _ in paths[:j]]
    expected = np.einsum("ij,j->i", distances, p)
    distance = fit._distances(target)
    residual = np.array([distance(seq) for seq, _, _ in paths]) - expected
    residual -= np.dot(residual, p)
    columns = np.column_stack([x[:, 1:], expected])
    columns -= np.sum(p[:, None] * columns, axis=0)
    gram = np.einsum("i,ij,ik->jk", p, columns, columns)
    rhs = np.einsum("i,ij,i->j", p, columns, residual)
    return gram, rhs


def _solve(gram, rhs):
    if not np.any(gram):
        raise ValueError("Training lattice has no competing hypotheses")
    regular = np.diag(np.diag(gram).clip(min=20))
    shift = (2.5 * np.linalg.solve(gram + 0.125 * regular, rhs)[:-1]).round(6)
    # A +d change to the LM removes d from graph cost. The non-LM
    # graph-plus-LM term therefore cancels. Fold all shifts into Tiny.wrap.
    w = cal.WEIGHTS
    delta = shift / (w[2] - w[0] - 2 / 3)
    delta[:3] *= [0.75, 0.15, 0.0375]
    values = delta + [0.75, 0.15, 0.0375, 0.9, 0.0, 0.0, 0.125, 0.0]
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite English class correction")
    return tuple(values.round(3).tolist())


def _nbest(root, split, tiny, raw):
    # The graph term must already include the Tiny adjustment before path
    # selection. Apply the 17 inherited arc weights only in _features.
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        cal._original(root, split, work)
        kaldi_full._run(
            root,
            """
            cd "$1"
            lattice-rmali ark:original.ark ark:rm
            lattice-expand-ngram --n=4 ark:rm ark,t:expanded
            """,
            work,
        )
        lm = tiny.wrap(raw)
        with (work / "expanded").open() as src, (work / "tiny").open("w") as out:
            for line in src:
                key = line.strip()
                if not key:
                    continue
                out.write(key + " \n")
                rows = iter(lambda: src.readline().strip(), "")
                out.writelines(cal._calibrate(rows, lm, None, lm_only=True))
                out.write("\n")
        kaldi_full._run(
            root,
            """
            cd "$1"
            lattice-to-nbest --acoustic-scale=0.06666666666666667 --n=64 ark:tiny ark:nbest
            nbest-to-linear ark:nbest ark:/dev/null ark,t:hyp ark,t:graph ark,t:ac
            """,
            work,
        )
        return fit._read_nbest(work)


def _estimate(rows, refs, active, ids, features):
    if rows.keys() != active.keys() or refs.keys() != active.keys():
        raise ValueError("Unmatched training candidates")
    gram = np.zeros((9, 9))
    rhs = np.zeros(9)
    for k in sorted(refs):
        if active[k]:
            if not rows[k]:
                raise ValueError("Empty N-best list for active utterance")
            target = tuple(ids.get(w, -1) for w in refs[k])
            g, r = _system(rows[k], target, features)
            gram += g
            rhs += r
    return _solve(gram, rhs)


def _inputs(base, training):
    model = Path(base).resolve() / small_eval.PRIMARY["en"]
    if small_eval._digest(model / "exp/sat/tree") != kaldi_margin_fit.TREE100:
        raise ValueError("Use the 100h acoustic tree to hold out the calibration readers")
    data, split = kaldi_margin_fit._source(training)
    if split != "brief":
        raise ValueError("Expected the train-clean-360 brief sample")
    folder = model / "data/lang_fourgram"
    if (folder / "calibrate").read_text().strip() != "single":
        raise ValueError("Use the single-pass English arc recipe")
    tiny = kaldi_tiny.Tiny(
        (folder / "tri.bin").read_bytes(),
        (folder / "special.bin").read_bytes(),
        model / "data/lang_books/words.txt",
    )
    if not tiny.common or tiny.tuned:
        raise ValueError("Fit only the original common-word fallback")
    return model, data, tiny


def from_search(base, sample_dir, work, *, jobs=None):
    """Search without labels if jobs is set. Refit from the sealed search otherwise."""
    training = Path(sample_dir).resolve()
    model, data, tiny = _inputs(base, training)
    work = Path(work).resolve()
    if jobs is not None:
        if jobs < 1:
            raise ValueError("Expected a positive job count")
        small_eval._search(Path(base).resolve(), data, "en", "brief", work, jobs, "decode")
    models = {"primary": model}
    nj = small_eval._read_search(work)["nj"]
    small_eval.verify_search(models, data, "en", "brief", work, nj)
    lang = model / "data/lang_books"
    words = kaldi_score._words(lang / "words.txt")
    ids = {w: i for i, w in words.items() if w}
    lex = cal._lex(lang, words)
    raw = cal._lm(model / "data/lang_fourgram/G.carpa")
    with small_eval.rescoring(models, data, "en", "brief", work) as stage:
        root = stage / "primary"
        active = kaldi_gate.by_utterance(root, "brief")
        kaldi_full.rescore(root, "brief", fourgram=True)
        rows = _nbest(root, "brief", tiny, raw)
    refs, _ = sample.references(training, active)
    return _estimate(rows, refs, active, ids, _features(tiny, raw, lex))


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("base", "sample_dir", "work"):
        cli.add_argument(arg, type=Path)
    cli.add_argument("--jobs", type=int, help="First run a new independent acoustic search")
    print(from_search(**vars(cli.parse_args())))
