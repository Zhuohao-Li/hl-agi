"""Score lattice-best-path ark,t output against a complete Kaldi data split.

Run python -m experiments.asr.kaldi_score data/dev graph/words.txt hyp.txt
with the words.txt belonging to the decoding graph. Add --characters for
Mandarin graphs that emit multi-character words.
"""

import argparse
import csv
import sys
from pathlib import Path

from .speech import edits


def _keyed(path: Path) -> dict[str, list[str]]:
    rows = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            key, *items = line.split()
            if key in rows:
                raise ValueError(f"{path}: duplicate key {key}")
            rows[key] = items
    return rows


def _words(path: Path) -> dict[int, str]:
    words = {}
    for symbol, fields in _keyed(path).items():
        if len(fields) != 1 or not fields[0].isdecimal():
            raise ValueError(f"{path}: invalid word ID for {symbol}")
        index = int(fields[0])
        if index in words:
            raise ValueError(f"{path}: duplicate word ID {index}")
        # Strip graph bookkeeping, never unknown lexical items such as <unk>.
        word = symbol.casefold()
        if word in {"<eps>", "<s>", "</s>", "<sil>", "!sil"} or (
            word.startswith("#") and word[1:].isdigit()
        ):
            word = ""
        words[index] = word
    if not words:
        raise ValueError(f"{path}: empty word table")
    return words


def _characters(words: list[str]) -> list[str]:
    # Match the alphanumeric units in speech.tokens(..., "zh"). Preserve
    # special symbols such as <unk> and [noise] as one token each.
    return [unit for word in words for unit in (word if word.isalnum() else (word,))]


def transcripts(words_txt, hyp_txt, *, characters=False) -> dict[str, list[str]]:
    """Convert an archive to tokens without reading reference text or metadata."""
    words = _words(Path(words_txt))
    output = {}
    for key, ids in _keyed(Path(hyp_txt)).items():
        if ids[:1] == ["["] and ids[-1:] == ["]"]:
            ids = ids[1:-1]
        hyp = []
        for item in ids:
            if not item.isdecimal() or int(item) not in words:
                raise ValueError(f"{key}: unknown word ID {item}")
            word = words[int(item)]
            if word:
                hyp.append(word)
        output[key] = _characters(hyp) if characters else hyp
    return output


def compare(data_dir, hyps, *, characters=False):
    """Score already tokenized predictions, counting missing utterances as deletions."""
    directory = Path(data_dir)
    refs = _keyed(directory / "text")
    mapping = _keyed(directory / "id_map.tsv")
    if not refs or any(not row for row in refs.values()):
        raise ValueError("Missing or empty reference text")
    if refs.keys() != mapping.keys() or any(len(row) != 1 for row in mapping.values()):
        raise ValueError("id_map.tsv must map every text key to exactly one original ID")
    if len({row[0] for row in mapping.values()}) != len(refs):
        raise ValueError("Duplicate original ID in id_map.tsv")

    extras = hyps.keys() - refs.keys()
    if extras:
        raise ValueError(f"Unexpected hypothesis key {min(extras)}")
    scores = []
    for key, reference in refs.items():
        ref = [token.casefold() for token in reference]
        if characters:
            ref = _characters(ref)
        hyp = hyps.get(key, [])
        scores.append((mapping[key][0], len(ref), len(hyp), edits(ref, hyp)))
    return scores


def read(
    data_dir: Path | str, words_txt: Path | str, hyp_txt: Path | str, *, characters: bool = False
) -> list[tuple[str, int, int, int]]:
    """Return (original ID, reference tokens, decoded tokens, edits) in text order.

    With characters=True, split both sides before counting tokens and edits.
    """
    hyps = transcripts(words_txt, hyp_txt, characters=characters)
    return compare(data_dir, hyps, characters=characters)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path, help="Split with text and id_map.tsv")
    parser.add_argument("words_txt", type=Path, help="graph/words.txt or data/lang/words.txt")
    parser.add_argument("hyp_txt", type=Path, help="lattice-best-path text archive")
    parser.add_argument(
        "--characters", action="store_true", help="Score characters, keeping special symbols intact"
    )
    args = parser.parse_args()
    rows = read(args.data_dir, args.words_txt, args.hyp_txt, characters=args.characters)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["id", "reference", "recognized", "edits"])
    writer.writerows(rows)
    count = sum(r[1] for r in rows)
    errors = sum(r[3] for r in rows)
    empty = sum(r[2] == 0 for r in rows)
    print(
        f"utterances={len(rows)}, empty={empty}, "
        f"token error rate {errors}/{count} = {errors / count:.2%}",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
