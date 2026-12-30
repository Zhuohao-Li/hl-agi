"""How many errors can a word reranker possibly fix on a dev-clean search?

Freeze the predictions first. Independently choosing from posterior bins
can combine words that never appeared together on a single lattice path.
The minimum distances below describe headroom, never recognition WER.
"""

import argparse
import json
from collections import Counter
from itertools import pairwise
from pathlib import Path

from . import kaldi_clean_dev, kaldi_clean_eval, kaldi_full, kaldi_gate, kaldi_score, small_eval
from .speech import edits


def distance(bins, ref):
    """Minimum edit count across the Cartesian product, where '' consumes no word."""
    previous = list(range(len(ref) + 1))
    for choices in bins:
        if not choices:
            raise ValueError("Empty candidate set")
        skip = int("" not in choices)
        current = [previous[0] + skip]
        for i, word in enumerate(ref):
            current.append(
                min(previous[i + 1] + skip, current[i] + 1, previous[i] + (word not in choices))
            )
        previous = current
    return previous[-1]


def summarize(capture, words, refs, predictions):
    if not refs or capture.keys() != refs.keys() or predictions.keys() != refs.keys():
        raise ValueError("Expected posteriors for every utterance")
    if words.get(0) != "":
        raise ValueError("Expected epsilon at index zero")
    vocab = set(words.values())
    totals = Counter()
    for key, ref in refs.items():
        bins = []
        for row in capture[key]:
            if any(a[1] < b[1] for a, b in pairwise(row)):
                raise ValueError("Unordered posterior bin")
            bins.append([words[w] for w, prob in row if prob > 0])
        totals["reference"] += len(ref)
        totals["oov"] += sum(word not in vocab for word in ref)
        totals["final"] += edits(ref, predictions[key])
        for k in (1, 2, 3, 5, None):
            totals[f"top_{k}" if k else "all"] += distance((set(row[:k]) for row in bins), ref)
        # Lock the original segmentation. A silent leader stays silent and a
        # nonempty leader can be replaced only by another spoken word.
        voiced = (set(row) - {""} for row in bins if row[0])
        totals["substitutions_only"] += distance(voiced, ref)
    return dict(totals)


def diagnose(base, development, split, work):
    model = base.resolve() / small_eval.PRIMARY["en"]
    models = {"primary": model}
    data = development.resolve() / split / "data" / split
    kaldi_clean_eval.check_speakers(data, kaldi_clean_dev.SPLITS[split][0])
    work = work.resolve()
    jobs = json.loads((work / "decode.json").read_text())["nj"]
    small_eval.verify_search(models, data, "en", split, work, jobs)
    capture = {}
    with small_eval.rescoring(models, data, "en", split, work) as tmp:
        root = tmp / "primary"
        if not all(kaldi_gate.by_utterance(root, split).values()):
            raise ValueError("Expected a calibrated search without first-pass fallbacks")
        words = kaldi_score._words(root / "data/lang_books/words.txt")
        predictions = kaldi_full.gated(root, split, capture=capture)
    # Only now open the references, outside the decoder workspace.
    refs, _ = kaldi_clean_eval.references(data, split, predictions)
    return summarize(capture, words, refs, predictions)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("development", type=Path)
    p.add_argument("split", choices=("practice", "probe", "select"))
    p.add_argument("work", type=Path)
    args = p.parse_args()
    print(json.dumps(diagnose(**vars(args))))


if __name__ == "__main__":
    main()
