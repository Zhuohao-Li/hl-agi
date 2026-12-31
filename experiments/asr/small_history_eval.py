"""Compare isolated and causal listening on the locked three-clip development sessions."""

import argparse
import csv
import re
import subprocess
import sys
from pathlib import Path

from . import kaldi_causal_eval, kaldi_confirm, small_assets, small_run
from .speech import edits, tokens


def _listen(package, work, lang, current, previous):
    command = [sys.executable, "-I", package, "listen", lang, current, "--work", work]
    if previous:
        command.extend(["--history", *previous])
    lines = subprocess.check_output(command, text=True, encoding="utf-8").splitlines()
    if len(lines) != 1:
        raise ValueError("Expected just the current transcript")
    text = lines[0].casefold()
    # Keep unknowns as one edit even when the CLI concatenates Mandarin characters.
    return text.split() if lang == "en" else re.findall(r"<[^>]+>|\[[^\]]+\]|\S", text)


def evaluate(package, work, lang):
    """Complete every listen call before opening reference text. Emit only counts."""
    digest = small_run._key(package)
    fingerprint, _ = small_assets.verify(work, digest)
    paths = {
        key: kaldi_confirm.CACHE / f"{lang}-{index:04d}.wav"
        for language, index, key in kaldi_confirm._lock()
        if language == lang
    }
    groups = kaldi_causal_eval.sessions(lang, "confirm", {key: key for key in paths})
    predictions = {}
    for group in groups:
        past = []
        for key in group:
            wav = paths[key]
            solo = _listen(package, work, lang, wav, ())
            replay = _listen(package, work, lang, wav, tuple(past)) if past else solo
            predictions[key] = (len(past), solo, replay)
            past.append(wav)
    if small_run._key(package) != digest or small_assets.verify(work, digest)[0] != fingerprint:
        raise ValueError("Decoder changed during history comparison")
    refs = {}
    for wav, text, language, key in kaldi_confirm.records():
        if language == lang:
            if key in refs or paths.get(key) != wav:
                raise ValueError("Changed development WAV or ID")
            refs[key] = tokens(text, lang)
    if refs.keys() != predictions.keys():
        raise ValueError("Incomplete development comparison")
    return [
        (
            lang,
            key,
            history,
            len(refs[key]),
            edits(refs[key], solo),
            edits(refs[key], replay),
            digest,
        )
        for key, (history, solo, replay) in predictions.items()
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lang", choices=("en", "zh"))
    parser.add_argument("package", type=Path, help="Local compact zipapp with --history")
    parser.add_argument("work", type=Path, help="Its prepared decoder directory")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output path")
    rows = evaluate(args.package, args.work, args.lang)
    with args.output.open("x", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("lang", "id", "history", "reference", "isolated", "replay", "sha256"))
        writer.writerows(rows)
    for count in range(3):
        group = [r for r in rows if r[2] == count]
        ref, solo, replay = (sum(row[i] for row in group) for i in (3, 4, 5))
        print(f"{args.lang} history {count} | {len(group)} clips | {solo} -> {replay} / {ref}")


if __name__ == "__main__":
    main()
