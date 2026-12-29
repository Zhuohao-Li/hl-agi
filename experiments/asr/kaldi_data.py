"""Export local, verified speech to Kaldi data directories without copying audio."""

import argparse
from collections import defaultdict
from pathlib import Path

from .speech import tokens


def _rows(lang, split):
    """Return (path, text, speaker, original ID) without opening unrelated evaluations."""
    if split in ("holdout", "fresh"):
        if split == "holdout":
            from .holdout import records
        else:
            from .fresh import records

        # Each evaluation recording is its own speaker for normalization/adaptation.
        selected = (r for r in records() if r[2] == lang)
        return [
            (path, text, f"{split}-{i:06d}", key) for i, (path, text, _, key) in enumerate(selected)
        ]

    if lang == "zh":
        from .aishell_train import records
    else:
        from .libri_train import records
    rows = records()
    held = rows[-1][2]
    if split == "train":
        return [r for r in rows if r[2] != held]
    if split != "dev":
        raise ValueError("Unknown split")
    from .score_speech import subset

    dev = [(path, text, held, key) for path, text, _, key in subset(lang, "dev")]
    if dev != [r for r in rows if r[2] == held][:12] or len(dev) != 12:
        raise ValueError("Development set differs from the held speaker's first 12 utterances")
    return dev


def export(lang: str, root: Path, split: str, *, by_speaker=False):
    if by_speaker and split not in ("holdout", "fresh"):
        raise ValueError("--by-speaker requires --split holdout or --split fresh")
    return write_rows(lang, root, split, _rows(lang, split), by_speaker=by_speaker)


def write_rows(lang: str, root: Path, split: str, records, *, by_speaker=False):
    """Write five UTF-8 files sorted by Kaldi key. Return utterance and speaker counts."""
    if not split.isidentifier():
        raise ValueError("Expected a simple split name")
    if by_speaker:
        from .kaldi_groups import speaker_id

    speakers = defaultdict(list)
    rows = []
    seen = set()
    for i, (path, text, speaker, original) in enumerate(records):
        if by_speaker:
            speaker = speaker_id(lang, split, original)
        words = tokens(text, lang)
        if not words or original in seen:
            raise ValueError(f"Empty transcript or repeated ID: {original}")
        seen.add(original)
        # A speaker prefix followed by '-' keeps utterance and speaker sorts consistent.
        utt = f"{speaker}-{i:06d}"
        speakers[speaker].append(utt)
        # Source loaders already verify mono PCM16 at 16 kHz.
        rows.append((utt, speaker, path.resolve(), " ".join(words), original))
    if not rows:
        raise ValueError(f"No {lang} utterances in {split}")
    rows.sort()
    directory = Path(root) / "data" / (split + "_spk" if by_speaker else split)
    directory.mkdir(parents=True, exist_ok=True)

    def write(name, lines):
        (directory / name).write_text("".join(line + "\n" for line in lines), encoding="utf-8")

    write("wav.scp", (f"{utt} {path}" for utt, _, path, _, _ in rows))
    write("text", (f"{utt} {text}" for utt, _, _, text, _ in rows))
    write("utt2spk", (f"{utt} {speaker}" for utt, speaker, *_ in rows))
    write("spk2utt", (f"{spk} {' '.join(speakers[spk])}" for spk in sorted(speakers)))
    write("id_map.tsv", (f"{utt}\t{key}" for utt, _, _, _, key in rows))
    return len(rows), len(speakers)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lang", choices=("zh", "en"))
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--split",
        choices=("train", "dev", "holdout", "fresh"),
        help="Export one split only. Defaults to train and dev.",
    )
    parser.add_argument(
        "--by-speaker",
        action="store_true",
        help="Group evaluation recordings by speaker in a separate <split>_spk directory.",
    )
    args = parser.parse_args()
    if args.by_speaker and args.split not in ("holdout", "fresh"):
        parser.error("--by-speaker requires --split holdout or --split fresh")
    for split in [args.split] if args.split else ["train", "dev"]:
        n, speakers = export(args.lang, args.root, split, by_speaker=args.by_speaker)
        print(f"{args.lang} {split} {n} utterances, {speakers} speakers", flush=True)


if __name__ == "__main__":
    main()
