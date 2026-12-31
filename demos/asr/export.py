"""Regenerate the offline slider from two verified dev-clean rescoring passes."""

import argparse
import base64
import csv
import hashlib
import json
import subprocess
import wave
from pathlib import Path

import numpy as np

from experiments.asr import (
    kaldi_calibration,
    kaldi_clean_dev,
    kaldi_clean_eval,
    kaldi_full,
    kaldi_margin,
    kaldi_score,
    small_eval,
)
from experiments.asr.speech import edits

# LibriSpeech dev-clean, two readings from the same chapter. Verify uncompressed PCM.
EXAMPLES = {
    "2035-147961-0036": "d8545255c865301711e2fba37f9ce67d73cc4f9599cb96db9819180271fc7dc3",
    "2035-147961-0024": "ee84cb0c56976ff00d0e878c6889c0b6cc51842edce88bf137adb883e04fa8e9",
}
FILES = {
    "previous.bin": "2af7c32360694b7aada351ed89f16c1c3988b77fc247368197021cf4e4f42188",
    "margin.bin": "0e4c82cbf0a49509a3f94b91de02829f88aa621e6174ffef28ac6b1bec686946",
}
DATA = Path(kaldi_clean_eval.__file__).with_name("english-hl-compact.csv")
MARKER = '<script id="replay-data" type="application/json">'


def preview(path, key, ffmpeg):
    """Level-match the audio examples for listening only, after all predictions."""
    with wave.open(str(path)) as audio:
        if audio.getparams()[:3] != (1, 2, 16000):
            raise ValueError("Expected mono 16 kHz PCM16")
        pcm = audio.readframes(audio.getnframes())
    if hashlib.sha256(pcm).hexdigest() != EXAMPLES[key]:
        raise ValueError(f"Unexpected audio for {key}")
    samples = np.frombuffer(pcm, "<i2").astype(float)
    peaks = [np.max(np.abs(chunk)) for chunk in np.array_split(samples, 108)]
    gain = 0.8 * 32767 / max(peaks)
    mp3 = subprocess.run(
        [
            ffmpeg,
            "-v",
            "error",
            "-f",
            "s16le",
            "-ar",
            "16000",
            "-ac",
            "1",
            "-i",
            "-",
            "-map_metadata",
            "-1",
            "-c:a",
            "libmp3lame",
            "-b:a",
            "64k",
            "-f",
            "mp3",
            "-",
        ],
        input=np.rint(samples * gain).astype("<i2").tobytes(),
        capture_output=True,
        check=True,
    ).stdout
    return {
        "audio": base64.b64encode(mp3).decode(),
        "peaks": [round(100 * p / max(peaks)) for p in peaks],
    }


def winners(engine, bins, words):
    """Keep only the strongest positive challenger per slot for cutoffs >= 0."""
    best = {}
    for j, word, gap, features, prior in engine.pairs(bins):
        score = float(prior + np.dot(features, engine.weights[gap]))
        if score > best.get(j, (0, ""))[0]:
            best[j] = (score, words[word] if word else "")
    leaders, changes = [], []
    for j, row in enumerate(bins):
        first = row[0][0]
        if j in best:
            score, word = best[j]
            changes.append([len(leaders), word, score])
        elif not first:
            continue
        leaders.append(words[first] if first else "")
    return leaders, changes


def local_ids(key, old_errors, leaders, changes, reference):
    """Clip-local tokens preserve edit distance. Only the two examples need actual words."""
    vocab = {"": 0}

    def token(word):
        return vocab.setdefault(word, len(vocab))

    start = [token(word) for word in leaders]
    alternatives = [[i, token(word), score] for i, word, score in changes]
    target = [token(word) for word in reference]
    return [key, old_errors, start, alternatives, target], list(vocab)


def check_tables(old, new):
    path = Path(small_eval.PRIMARY["en"]) / "data/lang_fourgram"
    for folder, name in ((old / path, "previous.bin"), (new / path, "margin.bin")):
        if small_eval._digest(folder / name) != FILES[name]:
            raise ValueError(f"Wrong reranking parameters in {name}")
    if (old / path / "margin.bin").exists():
        raise ValueError("Expected only the context table in the baseline")
    shared = {p.name for p in (old / path).iterdir()} - {"previous.bin"}
    if shared | {"margin.bin"} != {p.name for p in (new / path).iterdir()}:
        raise ValueError("Unexpected language table files")
    for name in shared:
        if small_eval._digest(old / path / name) != small_eval._digest(new / path / name):
            raise ValueError(f"Changed shared file {name}")


def capture(old, new, data, split, work):
    """Require the same features, lattice hashes and posterior bins for both scores."""
    models = {"primary": old / small_eval.PRIMARY["en"]}
    jobs = small_eval._read_search(work)["nj"]
    small_eval.verify_search(models, data, "en", split, work, jobs)
    kaldi_clean_eval.check_speakers(data, kaldi_clean_dev.SPLITS[split][0])
    bins, other = {}, {}
    with small_eval.rescoring(models, data, "en", split, work) as tmp:
        before = kaldi_full.gated(tmp / "primary", split, capture=bins)
    with small_eval.rescoring(models, data, "en", split, work, rerank=new) as tmp:
        root = tmp / "primary"
        after = kaldi_full.gated(root, split, capture=other)
        if bins != other or before.keys() != after.keys():
            raise ValueError("Different candidates or missing predictions")
        lang, tables = root / "data/lang_books", root / "data/lang_fourgram"
        words = kaldi_score._words(lang / "words.txt")
        grammar = kaldi_calibration._syntax(
            tables / "syntax.bin", lang / "words.txt", kaldi_calibration._lm(tables / "G.carpa")
        )
        engine = kaldi_margin.Margin(
            grammar, kaldi_calibration._lex(lang, words), (tables / "margin.bin").read_bytes()
        )
        decisions = {k: winners(engine, rows, words) for k, rows in bins.items()}
    return before, after, decisions


def export(old, new, dev, work, ffmpeg):
    check_tables(old, new)
    with DATA.open() as stream:
        audit = {r["id"]: r for r in csv.DictReader(stream)}
    rows, examples = [], {}
    for split, folder in zip(("probe", "select"), work, strict=True):
        data = dev / split / "data" / split
        before, after, decisions = capture(old, new, data, split, folder)
        refs, ids = kaldi_clean_eval.references(data, split, after)
        files = kaldi_score._keyed(data / "wav.scp")
        for k in sorted(refs):
            key, ref = ids[k][0], refs[k]
            leaders, changes = decisions[k]
            output = leaders.copy()
            for i, word, _ in changes:
                output[i] = word
            if list(filter(None, output)) != after[k]:
                raise ValueError(f"Replay changed the decoded words for {key}")
            record = audit.pop(key)
            counts = len(ref), edits(ref, before[k]), edits(ref, after[k])
            if record["split"] != split or counts != tuple(
                int(record[f]) for f in ("reference", "previous", "margin")
            ):
                raise ValueError(f"Published edit counts differ for {key}")
            row, vocabulary = local_ids(key, counts[1], leaders, changes, ref)
            rows.append(row)
            if key in EXAMPLES:
                if before[k] != leaders or len(changes) != 1:
                    raise ValueError("Expected a single contrast with the original table")
                examples[key] = {"words": vocabulary, **preview(files[k][0], key, ffmpeg)}
    if audit or examples.keys() != EXAMPLES.keys():
        raise ValueError("Incomplete replay")
    return {"examples": examples, "rows": rows}


def embed(template, payload):
    """Keep each recording on its own line in the standalone page."""

    def encode(obj):
        return json.dumps(obj, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")

    start, end = template.split(MARKER)
    rows = ",\n".join(map(encode, payload["rows"]))
    body = '\n{"examples":' + encode(payload["examples"]) + ',"rows":[\n' + rows + "\n]}\n"
    return start + MARKER + body + "</script>" + end.split("</script>", 1)[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("margin", type=Path)
    parser.add_argument("development", type=Path)
    parser.add_argument(
        "work", type=Path, nargs=2, help="Sealed probe and select search directories"
    )
    parser.add_argument("output", type=Path)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    args = parser.parse_args()
    payload = export(
        args.previous.resolve(),
        args.margin.resolve(),
        args.development.resolve(),
        [p.resolve() for p in args.work],
        args.ffmpeg,
    )
    template = Path(__file__).with_name("replay.html").read_text()
    with args.output.open("x") as result:
        result.write(embed(template, payload))


if __name__ == "__main__":
    main()
