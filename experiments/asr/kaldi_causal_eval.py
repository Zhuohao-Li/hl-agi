"""Compare isolated and three-clip SAT decoding on prepared dev or confirm features.

python -m experiments.asr.kaldi_causal_eval dev
The session order is original recording ID, independent of duration and Kaldi ID.
--fourgram applies the same final-lattice rescoring to both conditions.
"""

import argparse
from collections import defaultdict
from pathlib import Path

from . import kaldi_audit, kaldi_causal, kaldi_score
from .kaldi_setup import BASE

SIZES = {"dev": (1, 12), "confirm": (40, 3)}


def sessions(lang, split, ids):
    speakers, count = SIZES[split]
    by_speaker = defaultdict(list)
    for utt, original in ids.items():
        key, speaker = kaldi_audit.identify(lang, original)
        if key != original:
            raise ValueError("Expected original recording IDs")
        by_speaker[speaker].append((key, utt))
    if len(set(ids.values())) != len(ids) or len(by_speaker) != speakers:
        raise ValueError("Repeated recording or unexpected number of speakers")
    groups = []
    for speaker in sorted(by_speaker):
        keys = [utt for _, utt in sorted(by_speaker[speaker])]
        if len(keys) != count:
            raise ValueError(f"Expected {count} clips for speaker {speaker}")
        groups.extend(keys[i : i + 3] for i in range(0, count, 3))
    return groups


def evaluate(lang, split, base=BASE, system="scale", *, fourgram=False):
    if lang not in ("zh", "en") or split not in SIZES:
        raise ValueError("Expected zh or en and dev or confirm")
    root = kaldi_causal.acoustic_root(base, lang, system, fourgram=fourgram)
    data = base / lang / "data" / split
    ids = kaldi_audit._table(data / "id_map.tsv")
    groups = sessions(lang, split, ids)

    def decode(sessions):
        return kaldi_causal.decode(root, data / "feats.scp", sessions, lang=lang, fourgram=fourgram)

    isolated = decode([[u] for g in groups for u in g])
    history = decode(groups)
    for first, _, _ in groups:
        if isolated[first] != history[first]:
            raise ValueError(f"First transcript differs for {first}")

    # Open reference text only after both independent decoding runs finish.
    def errors(hyp):
        rows = kaldi_score.compare(data, hyp, characters=lang == "zh")
        return {key: (n, edits) for key, n, _, edits in rows}

    before, after = errors(isolated), errors(history)
    for pos in (1, 2, 3, "all"):
        keys = [ids[u] for group in groups for i, u in enumerate(group, 1) if pos in (i, "all")]
        n = sum(before[k][0] for k in keys)
        a, b = (sum(scores[k][1] for k in keys) for scores in (before, after))
        print(
            f"{lang} {split} pos={pos} clips={len(keys)} isolated={a}/{n} ({a / n:.2%}) "
            f"history={b}/{n} ({b / n:.2%}) gain={(a - b) * 100 / n:+.2f}pp system={system}"
            + (" fourgram=true" if fourgram else ""),
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=SIZES)
    parser.add_argument("--lang", choices=("zh", "en"))
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--system", default="scale", help="Acoustic fit for both conditions")
    parser.add_argument("--fourgram", action="store_true", help="Rescore both final lattices")
    args = parser.parse_args()
    for lang in (args.lang,) if args.lang else ("zh", "en"):
        evaluate(lang, args.split, args.base, args.system, fourgram=args.fourgram)


if __name__ == "__main__":
    main()
