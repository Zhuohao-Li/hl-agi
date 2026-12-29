"""Check decoded audio identities and text overlap without running a recognizer."""

from . import (
    aishell_train,
    confirmation,
    english_text,
    holdout,
    libri_train,
    mandarin_text,
    sentences,
)
from .speech import tokens


def check_audio(train, tests):
    training = {sentences._pcm_digest(path) for path, *_ in train}
    held = [sentences._pcm_digest(path) for path, *_ in tests]
    if len(set(held)) != len(held):
        raise ValueError("Repeated evaluation audio")
    if not training.isdisjoint(held):
        raise ValueError("Evaluation recording present in the training cache")


def main():
    training = aishell_train.records() + libri_train.records()
    last = holdout.records()
    tests = sentences.records() + confirmation.records() + last
    check_audio(training, tests)
    print(
        f"{len(training)} training and development clips, {len(tests)} test clips, no identical PCM across splits"
    )
    for lang, corpus in [("zh", mandarin_text), ("en", english_text)]:
        known = {tuple(tokens(text, lang)) for text in corpus.sentences()}
        duplicates = [
            key
            for _, text, language, key in last
            if language == lang and tuple(tokens(text, lang)) in known
        ]
        print(lang, len(duplicates), "holdout transcripts found in training text", *duplicates)


if __name__ == "__main__":
    main()
