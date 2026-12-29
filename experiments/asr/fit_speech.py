"""Estimate a small left-to-right acoustic model using labeled training speech only."""

import argparse
import itertools
from collections import Counter

import numpy as np

from .acoustic import read_wav
from .align import align
from .g2p import supplement_english
from .pronounce import lexicon
from .speech import CACHE, D, Emissions, Speech, frames, tokens


def state_path(words, table):
    return np.array([0, *itertools.chain.from_iterable((*table[t], 0) for t in words)], np.int32)


def initial(x, path):
    # Allow silence at both ends, with equal duration per interior state.
    sounds = path[path != 0]
    n = len(x)
    margin = min(n // 12, (n - len(sounds)) // 2)
    indices = np.arange(n - 2 * margin) * len(sounds) // (n - 2 * margin)
    return np.pad(sounds[indices], margin)


def fit_round(examples, states, model=None):
    mass = np.zeros(states, np.float64)
    sums = np.zeros((states, D), np.float64)
    squares = np.zeros_like(sums)
    for x, path in examples:
        assigned = initial(x, path) if model is None else align(model(x), path)
        # Consecutive frames occupying the same state form a run.
        starts = np.r_[0, np.flatnonzero(np.diff(assigned)) + 1]
        ids = assigned[starts]
        np.add.at(mass, ids, np.diff(np.r_[starts, len(x)]))
        np.add.at(sums, ids, np.add.reduceat(x, starts, axis=0))
        np.add.at(squares, ids, np.add.reduceat(x * x, starts, axis=0))
    # Unit-variance pseudocounts keep rare phones away from a singular fit.
    mean = sums / (mass[:, None] + 25)
    var = (squares + 25) / (mass[:, None] + 25) - mean * mean
    return mean.astype("f"), np.maximum(0.15, var).astype("f")


def training_data(rows, lang, supplement=False):
    if supplement and lang != "en":
        raise ValueError("Pronunciation supplementation is only available for English")
    utterances = [(path, tokens(text, lang)) for path, text, *_ in rows]
    counts = Counter(itertools.chain.from_iterable(words for _, words in utterances))
    lex = lexicon(sorted(counts), lang)
    # Guesses help align speech, but only exact words are exported to the decoder.
    vocabulary = sorted(lex)
    if supplement:
        lex.update(supplement_english(counts.keys() - lex.keys()))
    phones = sorted({p for seq in lex.values() for p in seq})
    ids = {phone: i for i, phone in enumerate(phones)}
    entries = [(word, tuple(ids[p] for p in lex[word]), counts[word]) for word in vocabulary]
    table = {
        word: tuple(3 * ids[p] + j for p in seq for j in (1, 2, 3)) for word, seq in lex.items()
    }
    examples = []
    for path, words in utterances:
        if not words or any(t not in table for t in words):
            continue
        path_ids = state_path(words, table)
        x = frames(read_wav(path))
        if len(x) >= np.count_nonzero(path_ids):
            examples.append((x, path_ids))
    return phones, entries, examples


def fit(rows, lang, rounds=8, supplement=False):
    phones, entries, examples = training_data(rows, lang, supplement=supplement)
    print(
        f"{lang} aligned utterances {len(examples)}/{len(rows)}, {len(entries)} spellings",
        flush=True,
    )
    if not examples:
        raise ValueError("No alignable training speech")
    model = None
    for iteration in range(rounds):
        mean, var = fit_round(examples, len(phones) * 3 + 1, model)
        model = Emissions(mean, var)
        if iteration in (0, 3, rounds - 1):
            yield iteration + 1, Speech(lang, phones, entries, mean, var)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lang", choices=("zh", "en"))
    parser.add_argument(
        "--supplement", action="store_true", help="Guess missing English training pronunciations"
    )
    args = parser.parse_args()
    if args.supplement and args.lang != "en":
        parser.error("--supplement requires en")
    if args.lang == "en":
        from .libri_train import records
    else:
        from .aishell_train import records

    rows = records()
    # Keep a speaker out of the acoustic fit while choosing the decoding cost.
    dev_speaker = rows[-1][2]
    train = [r for r in rows if r[2] != dev_speaker]
    held = [r for r in rows if r[2] == dev_speaker][:12]
    print(f"{len(train)} training, {len(held)} tuning with held speaker {dev_speaker}", flush=True)
    name = "en-plus" if args.supplement else args.lang
    for step, model in fit(train, args.lang, supplement=args.supplement):
        out = CACHE / f"{name}-{step}.hls"
        out.write_bytes(model.dump())
        print(step, out.name, out.stat().st_size, flush=True)


if __name__ == "__main__":
    main()
