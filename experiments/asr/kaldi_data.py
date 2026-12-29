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


def export(lang: str, root: Path, split: str):
    """Write five UTF-8 files sorted by Kaldi key. Return utterance and speaker counts."""
    speakers = defaultdict(list)
    rows = []
    seen = set()
    for i, (path, text, speaker, original) in enumerate(_rows(lang, split)):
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
    directory = Path(root) / "data" / split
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
    args = parser.parse_args()
    for split in [args.split] if args.split else ["train", "dev"]:
        n, speakers = export(args.lang, args.root, split)
        print(f"{args.lang} {split} {n} utterances, {speakers} speakers", flush=True)


if __name__ == "__main__":
    main()
