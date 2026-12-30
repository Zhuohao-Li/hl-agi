"""Extend the training dictionary without changing the deployed decoding graph."""

import re
from collections import Counter
from hashlib import sha256
from pathlib import Path

from experiments.asr import g2p, kaldi_variants, pronounce, small_lex

# Common weak forms, voicing alternatives and two frequent homographs.
# Admit a second path only if both pinned dictionaries attest it.
ALTERNATES = {
    "a": "EY",
    "an": "AH N",
    "and": "AE N D",
    "are": "ER",
    "been": "B AH N",
    "can": "K AH N",
    "for": "F ER",
    "has": "HH AH Z",
    "him": "IH M",
    "live": "L IH V",
    "or": "ER",
    "read": "R IY D",
    "that": "DH AH T",
    "the": "DH IY",
    "them": "DH AH M",
    "to": "T AH",
    "was": "W AH Z",
    "with": "W IH TH",
    "your": "Y UH R",
}


def _training_words(train):
    counts = Counter()
    seen = set()
    with train.open() as rows:
        for i, row in enumerate(rows, 1):
            fields = row.split()
            if len(fields) < 2 or fields[0] in seen:
                raise ValueError(f"Empty or duplicate training utterance on line {i}")
            seen.add(fields[0])
            counts.update(fields[1:])
    if not counts or any(not re.fullmatch("[a-z]+(?:'[a-z]+)*", w) for w in counts):
        raise ValueError("Expected normalized English training text")
    return counts


def build(train: Path, seed_dict: Path, lexicon: Path, output: Path):
    """Keep each seed primary, then use CMUdict, OpenSLR 11 and spelling in order."""
    if output.exists():
        raise FileExistsError(output)
    counts = _training_words(train)
    phones = set((seed_dict / "nonsilence_phones.txt").read_text().split())
    paths = {}
    for row in (seed_dict / "lexicon.txt").read_text().splitlines():
        word, sequence = row.split(maxsplit=1)
        if word in paths:
            raise ValueError(f"Duplicated seed word {word}")
        paths[word] = [sequence]
    if paths.get("<unk>") != ["SPN"]:
        raise ValueError("Missing seed <unk> SPN")
    source = lexicon.read_bytes()
    if sha256(source).hexdigest() != small_lex.SHA256:
        raise ValueError("Unexpected LibriSpeech dictionary checksum")
    libri = kaldi_variants.readings(source.decode().splitlines(), phones)
    cmu = kaldi_variants.readings(pronounce._dictionary("en").splitlines(), phones)
    stats = {"tokens": counts.total(), "types": len(counts), "seed": len(paths)}
    for name, table in (("cmu", cmu), ("libri", libri)):
        added = (counts.keys() - paths.keys()) & table.keys()
        paths.update({w: [table[w][0]] for w in added})
        stats[name] = len(added)
    missing = counts.keys() - paths.keys()
    stats["guessed"] = len(missing)
    if missing:
        guesses = g2p.supplement_english(missing)
        paths.update({w: [" ".join(guesses[w])] for w in missing})
    for word, seq in paths.items():
        if word != "<unk>" and (not seq[0].split() or not phones.issuperset(seq[0].split())):
            raise ValueError(f"Invalid phones for {word}")
    for word, alt in ALTERNATES.items():
        if (
            word in counts
            and alt != paths[word][0]
            and alt in cmu.get(word, ())
            and alt in libri.get(word, ())
        ):
            paths[word].append(alt)
    multi = [w for w in counts if len(paths[w]) > 1]
    stats.update(variants=len(multi), variant_tokens=sum(counts[w] for w in multi))
    kaldi_variants.write_dictionary(seed_dict, output, paths)
    return stats
