"""Build a Kaldi prepare_lang.sh dictionary from the two training text sources."""

import argparse
from collections import defaultdict
from pathlib import Path

from . import english_text, g2p, mandarin_text, pinyin_rules, pronounce
from .speech import tokens


def _training_words(path: Path, lang: str) -> set[str]:
    words = set()
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            fields = line.split()
            if len(fields) < 2 or any(tokens(w, lang) != [w] for w in fields[1:]):
                raise ValueError(f"Expected utterance ID and tokenized {lang} training text")
            words.update(fields[1:])
    if not words:
        raise ValueError("Empty training text")
    return words


def _readings(lang, vocabulary):
    if lang == "en":
        result = pronounce.lexicon(sorted(vocabulary), lang)
        result.update(g2p.supplement_english(vocabulary - result.keys()))
        return result

    pinyin = pinyin_rules.entries()
    result = {}
    for word in sorted(vocabulary & pinyin.keys()):
        syllable = pinyin[word]
        *initial, final = pronounce._mandarin(syllable[:-1])
        result[word] = (*initial, final + syllable[-1])
    return result


def _groups(phones):
    # Share one tree root among tones of each final. A question per tone
    # lets the tree split those roots when there is enough training audio.
    roots, tones = defaultdict(list), defaultdict(list)
    for phone in sorted(phones):
        if phone[-1].isdigit():
            roots[phone[:-1], True].append(phone)
            tones[phone[-1]].append(phone)
        else:
            roots[phone, False].append(phone)
    grouped = [" ".join(roots[key]) for key in sorted(roots)]
    questions = ["SIL SPN", *(" ".join(tones[t]) for t in sorted(tones))]
    return grouped, questions


def build(lang: str, root: Path):
    """Write the five Kaldi files and return audio, total vocabulary and phone counts."""
    if lang not in ("zh", "en"):
        raise ValueError("Expected zh or en")
    train = _training_words(root / "data/train/text", lang)
    texts = mandarin_text.sentences() if lang == "zh" else english_text.sentences()
    vocab = train | {w for text in texts for w in tokens(text, lang)}
    readings = _readings(lang, vocab)
    missing = sorted(w for w in train if not readings.get(w))
    if missing:
        raise ValueError(f"Missing training pronunciations: {missing[:10]}")
    phones = {p for word in train for p in readings[word]}
    # Text-only words may reuse these states but cannot introduce new phones.
    words = sorted(w for w, seq in readings.items() if seq and phones.issuperset(seq))
    grouped, questions = _groups(phones)
    folder = root / "data/local/dict"
    folder.mkdir(parents=True, exist_ok=True)

    def write(name, lines):
        (folder / f"{name}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    write("silence_phones", ["SIL", "SPN"])
    write("optional_silence", ["SIL"])
    write("nonsilence_phones", grouped)
    write("extra_questions", questions)
    write("lexicon", ["<unk> SPN", *(" ".join((w, *readings[w])) for w in words)])
    return len(train), len(words), len(phones)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lang", choices=("zh", "en"))
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    train, total, phones = build(args.lang, args.root)
    print(f"{args.lang} {train} audio words, {total} words plus <unk>, {phones} nonsilence phones")


if __name__ == "__main__":
    main()
