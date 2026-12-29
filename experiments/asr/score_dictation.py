"""Compare fixed voices and isolate supervised replay by speaker."""

import argparse
import csv
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import sha256

from . import fast_decode, holdout, listen, pronounce, recency
from .dictate import Dictation
from .feedback import Feedback
from .score_speech import subset
from .speech import edits, tokens

FIELDS = (
    "lang",
    "id",
    "speaker",
    "prior_clips",
    "reference",
    "wide",
    "frozen",
    "online",
    "notes_bytes",
    "seen_text",
)


@lru_cache(maxsize=1)
def _engine(lang):
    return Dictation(lang)


def _session(task):
    """One task owns one independent correction stream, or one frozen clip."""
    lang, speaker, indexed = task
    engine = _engine(lang)
    notes = Feedback(lang)
    results = []
    for position, (index, path, key, text) in enumerate(indexed):
        wav = listen.read_wav(path)
        old = listen.predict(engine.voice, wav, fast_decode.decode)
        observations = engine.observe(wav)
        frozen = engine.decode(observations)
        adapted = engine.decode(observations, notes) if speaker else None
        if not position and speaker and frozen != adapted:
            raise ValueError("First prediction must be independent of speaker history")
        reference = tokens(text, lang)
        before, after = edits(reference, old), edits(reference, frozen)
        if speaker:
            online = edits(reference, adapted)
            recency.correct(notes, reference)
            blob = notes.dump()
            notes = Feedback.restore(blob, lang)
        results.append(
            (
                index,
                [
                    lang,
                    key,
                    speaker,
                    position if speaker else "",
                    len(reference),
                    before,
                    after,
                    online if speaker else "",
                    len(blob) if speaker else "",
                ],
            )
        )
    return results


def _verify_dictionaries():
    # An interactive session can fall back to known pronunciations. Scored
    # online runs require the same new-word behavior on every machine.
    for lang, (url, expected) in pronounce.SOURCES.items():
        path = pronounce.CACHE / url.rsplit("/", 1)[1]
        if not path.is_file() or sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Missing or invalid {lang} dictionary. Run experiments.asr.pronounce")


def _tasks(split):
    if split in ("holdout", "dev"):
        _verify_dictionaries()
    groups = defaultdict(list)
    seen = {}
    if split == "fresh":
        from . import aishell_train, audit_speech, fresh, libri_train

        fresh.verify_disjoint()
        recordings = fresh.records()
        audit_speech.check_audio(aishell_train.records() + libri_train.records(), recordings)
    elif split == "holdout":
        from .speakers import mapping

        names = mapping()
        recordings = holdout.records()
    elif split == "dev":
        recordings = subset("zh", "dev") + subset("en", "dev")
    else:
        raise ValueError("Expected dev, holdout or fresh")
    for lang in ("zh", "en"):
        if lang == "zh":
            from .mandarin_text import sentences
        else:
            from .english_text import sentences
        known = {tuple(tokens(text, lang)) for text in sentences()}
        for i, (path, text, code, key) in enumerate(recordings):
            if code != lang:
                continue
            if split == "holdout":
                speaker = names[key] if lang == "zh" else key.split("-")[0]
            elif split == "dev":
                speaker = "S0723" if lang == "zh" else "460"
            else:
                speaker = ""
            groups[lang, speaker, speaker or key].append((i, path, key, text))
            seen[i] = int(tuple(tokens(text, lang)) in known)
    if len(seen) != len(recordings):
        raise ValueError("Missing speech rows")
    return [(lang, person, rows) for (lang, person, _), rows in groups.items()], seen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["dev", "holdout", "fresh"], default="dev")
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    tasks, seen = _tasks(args.split)
    if args.jobs == 1:
        sessions = list(map(_session, tasks))
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            sessions = list(pool.map(_session, tasks))
    rows = [row + [seen[i]] for i, row in sorted(pair for session in sessions for pair in session)]
    if len(rows) != len(seen):
        raise ValueError("Incomplete evaluation")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(FIELDS)
    writer.writerows(rows)
    for lang in ("zh", "en"):
        lines = [r for r in rows if r[0] == lang]
        for name in ("wide", "frozen", "online"):
            j = FIELDS.index(name)
            if lines[0][j] != "":
                total = sum(row[4] for row in lines)
                errors = sum(row[j] for row in lines)
                print(
                    lang,
                    name,
                    len(lines),
                    f"{errors}/{total} = {errors / total:.2%}",
                    file=sys.stderr,
                )


if __name__ == "__main__":
    main()
