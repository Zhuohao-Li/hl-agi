"""Replay eight disjoint three-clip sessions per speaker without changing the frozen recognizers.

This secondary analysis uses only recordings outside the earlier samples.
It does not replace or alter the independent full-test scores.
"""

import argparse
import csv
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

from . import kaldi_audit, kaldi_breakdown, kaldi_causal, kaldi_official, kaldi_score
from .kaldi_setup import BASE

SYSTEMS = {"en": ("deep", 40), "zh": ("context", 20)}


def select(lang, ids, excluded, *, count=8):
    """Take equally spaced complete triples in speaker-local recording order."""
    speakers = defaultdict(list)
    if not ids or count < 1 or len(set(ids.values())) != len(ids):
        raise ValueError("Expected unique IDs and a positive session count")
    for utt, key in ids.items():
        if key not in excluded:
            original, speaker = kaldi_audit.identify(lang, key)
            if original != key:
                raise ValueError("Expected original recording IDs")
            speakers[speaker].append((key, utt))
    groups = []
    for speaker in sorted(speakers):
        ordered = [utt for _, utt in sorted(speakers[speaker])]
        triples = len(ordered) // 3
        if triples < count:
            raise ValueError("Too few recordings for complete sessions")
        for i in range(count):
            start = 3 * ((2 * i + 1) * triples // (2 * count))
            groups.append(ordered[start : start + 3])
    if not groups:
        raise ValueError("No eligible speakers")
    return groups


def replay(base, lang, nj):
    system, speakers = SYSTEMS[lang]
    data = base / lang / "data/official"
    ids = kaldi_breakdown.verify_export(base, lang, require_features=True)
    old = kaldi_breakdown.partitions(lang, kaldi_official.records(lang))
    groups = select(lang, ids, old)
    if len(groups) != speakers * 8 or len(old) != 390 or not 1 <= nj <= len(groups):
        raise ValueError("Unexpected group coverage or parallelism")
    root = kaldi_causal.acoustic_root(base, lang, system, fourgram=True)

    def session(group):
        def decode(sessions):
            return kaldi_causal.decode(root, data / "feats.scp", sessions, lang=lang, fourgram=True)

        # Kaldi reuses decoder state (including its token hash capacity) across
        # utterances in one process. Give every triple its own pair of processes.
        plain = decode([[u] for u in group])
        history = decode([group])
        if set(plain) != set(group) or plain.keys() != history.keys():
            raise ValueError("Incomplete session replay")
        if plain[group[0]] != history[group[0]]:
            raise ValueError("History changed a first utterance")
        return plain, history

    plain, history = {}, {}
    with ThreadPoolExecutor(nj) as pool:
        for isolated, adapted in pool.map(session, groups):
            plain.update(isolated)
            history.update(adapted)

    # Both conditions must finish before looking up the reference for the same ID.
    keys = {u for group in groups for u in group}
    if plain.keys() != keys or history.keys() != keys:
        raise ValueError("Incomplete session replay")
    refs = kaldi_score._keyed(data / "text")
    for group in groups:
        for pos, u in enumerate(group, 1):
            ref = [word.casefold() for word in refs[u]]
            if lang == "zh":
                ref = kaldi_score._characters(ref)
            yield (
                lang,
                ids[u],
                pos,
                len(ref),
                *(kaldi_score.edits(ref, h[u]) for h in (plain, history)),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lang", choices=SYSTEMS)
    parser.add_argument("--nj", type=int, default=6)
    args = parser.parse_args()
    results = list(replay(BASE, args.lang, args.nj))
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(("lang", "id", "position", "reference", "isolated", "history"))
    out.writerows(results)
