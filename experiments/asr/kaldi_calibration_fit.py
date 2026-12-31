"""Fit the optional compact English lattice correction on labeled development data.

After kaldi_clean_eval --stage decode use --from-search BASE DEVELOPMENT WORK.
Alternatively, after kaldi_full.gated supply --input ROOT SPLIT DATA once per disjoint
calibration split. DATA contains text and id_map.tsv. The command requires
the complete practice set, either merged or in its original partitions.
The first seventeen coefficients go in kaldi_calibration.WEIGHTS.
"""

import argparse
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from experiments.asr import kaldi_full, kaldi_gate, kaldi_score

from . import kaldi_calibration as calibration


def _distances(reference):
    """Bit-parallel unit-cost edit distance to a fixed sequence of word IDs."""
    if not reference:
        return len
    lookup = defaultdict(int)
    for i, word in enumerate(reference):
        lookup[word] |= 1 << i
    last = 1 << (len(reference) - 1)

    def distance(hyp):
        score = len(reference)
        plus, minus = -1, 0
        for word in hyp:
            eq = lookup.get(word, 0)
            z = eq | minus
            x = (((eq & plus) + plus) ^ plus) | eq
            q = minus | ~(x | plus)
            t = plus & x
            if q & last:
                score += 1
            if t & last:
                score -= 1
            q = (q << 1) | 1
            plus = (t << 1) | ~(z | q)
            minus = q & z
        return score

    return distance


def _nbest(root, split):
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        calibration._original(root, split, work)
        kaldi_full._run(
            root,
            """
            cd "$1"
            lattice-to-nbest --acoustic-scale=0.06666666666666667 --n=64 ark:original.ark ark:nbest
            nbest-to-linear ark:nbest ark:/dev/null ark,t:hyp ark,t:graph ark,t:ac
            """,
            work,
        )
        return _read_nbest(work)


def _read_nbest(work):
    hyp, graph, ac = (kaldi_score._keyed(work / name) for name in ("hyp", "graph", "ac"))
    if hyp.keys() != graph.keys() or hyp.keys() != ac.keys():
        raise ValueError("Mismatched N-best archives")
    rows = defaultdict(list)
    for key, words in hyp.items():
        utt, rank = key.rsplit("-", 1)
        if int(rank) != len(rows[utt]) + 1:
            raise ValueError("Missing N-best candidate")
        if len(graph[key]) != 1 or len(ac[key]) != 1:
            raise ValueError("Expected one graph and one acoustic cost")
        rows[utt].append((tuple(map(int, words)), float(graph[key][0]), float(ac[key][0])))
    return rows


def _features(ids, graph, ac, lm, lex):
    bos, eos, language = lm
    seq = (bos, *ids, eos)
    terms = [language(seq[max(0, i - 3) : i + 1]) for i in range(1, len(seq))]
    lp, uni, bi, tri, bow = np.sum(terms, axis=0)
    counts = np.sum([lex(i) for i in ids], axis=0) if ids else np.zeros(10)
    return [graph + ac / 15, graph + lp, lp, uni, bi, tri, bow, *counts]


def _system(paths, reference, lm, lex):
    """Accumulate within-sentence, posterior-weighted normal equations."""
    x = np.array([_features(ids, g, a, lm, lex) for ids, g, a in paths])
    x -= x[0]
    p = np.exp(-x[:, 0] / 1.5)
    p /= p.sum()
    distances = np.zeros((len(paths), len(paths)))
    for j, (seq, _, _) in enumerate(paths):
        loss = _distances(seq)
        distances[j, :j] = distances[:j, j] = [loss(row[0]) for row in paths[:j]]
    expected = np.einsum("ij,j->i", distances, p)
    loss = _distances(reference)
    residual = np.asarray([loss(ids) for ids, _, _ in paths]) - expected
    residual -= np.dot(p, residual)
    features = np.column_stack([x, expected])
    features -= np.sum(p[:, None] * features, 0)
    gram = np.einsum("i,ij,ik->jk", p, features, features)
    rhs = np.einsum("i,ij,i->j", p, features, residual)
    return gram, rhs


def _examples(inputs, *, practice=False):
    # Validate the whole identity/label union before touching any candidates.
    # Keep this snapshot so the fit cannot reopen a different transcript.
    batches, labels, assignments = [], {}, []
    for folder, split, directory in inputs:
        root = Path(folder).resolve()
        data = Path(directory)
        refs = kaldi_score._keyed(data / "text")
        mapping = kaldi_score._keyed(data / "id_map.tsv")
        if not refs or refs.keys() != mapping.keys():
            raise ValueError("Mismatched calibration data")
        for key, identity in mapping.items():
            if len(identity) != 1 or identity[0] in labels or not refs[key]:
                raise ValueError("Missing or repeated calibration identity")
            labels[identity[0]] = refs[key]
        assignments.append((split, [mapping[k][0] for k in sorted(mapping)]))
        batches.append((root, split, refs))
    if practice:
        from . import kaldi_clean_dev

        kaldi_clean_dev.check_labels("practice", labels)
        # A jointly permuted transcript and ID map still has the right
        # label digest. Check the assignment to the anonymous lattice keys too.
        original = kaldi_clean_dev.practice_groups()
        for split, ordered in assignments:
            if split in original:
                if ordered != original[split]:
                    raise ValueError(f"Changed practice assignment in {split}")
            else:
                kaldi_clean_dev.check_ids("practice", ordered)
    for root, split, refs in batches:
        enabled = kaldi_gate.by_utterance(root, split)
        if enabled.keys() != refs.keys():
            raise ValueError("Mismatched calibration data")
        if practice:
            speakers = kaldi_score._keyed(root / "data" / split / "utt2spk")
            if speakers.keys() != refs.keys() or len({s for (s,) in speakers.values()}) != len(
                refs
            ):
                raise ValueError("Expected independent calibration recordings")
        if not any(enabled.values()):
            continue
        lang = root / "data/lang_books"
        words = kaldi_score._words(lang / "words.txt")
        ids = {w: i for i, w in words.items() if w}
        lex = calibration._lex(lang, words)
        lm = calibration._lm(root / "data/lang_fourgram/G.carpa")
        paths = _nbest(root, split)
        if paths.keys() != refs.keys():
            raise ValueError("Incomplete N-best calibration set")
        for key, ref in refs.items():
            if enabled[key]:
                target = tuple(ids.get(w.casefold(), -1) for w in ref)
                yield _system(paths[key], target, lm, lex)


def fit(inputs, *, practice=False):
    gram = np.zeros((18, 18))
    rhs = np.zeros(18)
    for a, b in _examples(inputs, practice=practice):
        gram += a
        rhs += b
    if not np.any(gram):
        raise ValueError("No distinct calibration candidates")
    scale = np.diag(gram).clip(min=20)
    weights = np.linalg.solve(gram + 0.125 * np.diag(scale), rhs)
    if not np.isfinite(weights).all():
        raise ValueError("Invalid calibration result")
    return tuple((weights * 2.5).round(6).tolist())


def from_search(base, development, work):
    """Rebuild the practice four-gram lattice without leaving labels in the search cache."""
    from . import kaldi_clean_dev, kaldi_clean_eval, small_eval

    split = "practice"
    data = Path(development).resolve() / split / "data" / split
    work = Path(work).resolve()
    kaldi_clean_eval.check_speakers(data, kaldi_clean_dev.SPLITS[split][0])
    models = {"primary": Path(base).resolve() / small_eval.PRIMARY["en"]}
    nj = int((work / "primary/exp/sat/decode_direct_practice/num_jobs").read_text())
    small_eval.verify_search(models, data, "en", split, work, nj)
    with small_eval.rescoring(models, data, "en", split, work) as tmp:
        root = tmp / "primary"
        kaldi_full.rescore(root, split, fourgram=True)
        return fit([(root, split, data)], practice=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", nargs=3, action="append", metavar=("ROOT", "SPLIT", "DATA"))
    source.add_argument("--from-search", nargs=3, metavar=("BASE", "DEVELOPMENT", "WORK"))
    args = parser.parse_args(argv)
    coeff = from_search(*args.from_search) if args.from_search else fit(args.input, practice=True)
    print("WEIGHTS =", coeff[:-1])
    print("Sequence risk coefficient (fit only)", coeff[-1])


if __name__ == "__main__":
    main()
