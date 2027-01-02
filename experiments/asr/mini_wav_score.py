"""Score a sealed raw-WAV run. Only aggregate statistics leave the private run."""

import argparse
import csv
import hashlib
import json
import re
import wave
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from . import kaldi_breakdown, kaldi_official, mini_wav, speech


def predictions(folder):
    """Check completeness and provenance before loading either reference set."""
    meta = json.loads((folder / "complete.json").read_text())
    initial = json.loads((folder / "start.json").read_text())
    path = folder / "predictions.jsonl"
    if (
        initial.get("package_sha256") != mini_wav.RELEASE
        or initial.get("runner_sha256") != mini_wav.RUNNER
        or any(meta.get(k) != v for k, v in initial.items())
        or meta["counts"] != mini_wav.COUNTS
        or meta["predictions_sha256"] != mini_wav.digest(path)
    ):
        raise ValueError("Wrong model, program or prediction digest")
    rows = {lang: {} for lang in mini_wav.COUNTS}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            lang, i = row["lang"], row["index"]
            if (
                lang not in rows
                or type(i) is not int
                or not 0 <= i < mini_wav.COUNTS[lang]
                or i in rows[lang]
                or not isinstance(row["text"], str)
                or not re.fullmatch(r"[0-9a-f]{64}", row["wav"])
            ):
                raise ValueError("Unexpected or duplicate WAV prediction")
            rows[lang][i] = row
    if {lang: len(group) for lang, group in rows.items()} != mini_wav.COUNTS:
        raise ValueError("Incomplete WAV predictions")
    return meta, rows


def hypothesis(text, lang):
    # Keep unknowns as errors. Splitting <unk> into letters changes Mandarin CER.
    text = text.casefold()
    return text.split() if lang == "en" else re.findall(r"<[^>]+>|\[[^\]]+\]|\S", text)


def measure(rows):
    units = sum(row["reference"] for row in rows)
    edits = sum(row["final"] for row in rows)
    return {
        "recordings": len(rows),
        "reference": units,
        "edits": edits,
        "error_rate": edits / units,
        "exact": sum(row["final"] == 0 for row in rows),
        "mean_per_clip": sum(row["final"] / row["reference"] for row in rows) / len(rows),
    }


def score(lang, rows):
    # The corpus verifier authenticates the source ID, PCM and normalized reference.
    records = kaldi_official.records(lang)
    if len(records) != len(rows):
        raise ValueError("Wrong test split size")
    earlier = kaldi_breakdown.partitions(lang, records)
    tokens, counts, samples = {}, [], 0
    for i, (wav, label, language, key) in enumerate(records):
        r = rows[i]
        if language != lang or r["wav"] != mini_wav.digest(wav):
            raise ValueError(f"Wrong WAV for {lang} {i}")
        with wave.open(str(wav)) as stream:
            samples += stream.getnframes()
        ref = speech.tokens(label, lang)
        hyp = hypothesis(r["text"], lang)
        tokens[f"official-{lang}-{i:04d}-{i:06d}"] = hyp
        counts.append(
            {
                "lang": lang,
                "sample": earlier.get(key, "new"),
                "id": key,
                "reference": len(ref),
                "recognized": len(hyp),
                "final": speech.edits(ref, hyp),
            }
        )
    data = json.dumps(tokens, sort_keys=True, ensure_ascii=False).encode()
    new = [row for row in counts if row["sample"] == "new"]
    summary = {
        "manifest_sha256": kaldi_official.CORPUS_SHA256[lang],
        "token_map_sha256": hashlib.sha256(data).hexdigest(),
        "samples_16khz": samples,
        "metric": "WER" if lang == "en" else "CER",
        "all": measure(counts),
        "new": measure(new),
    }
    return summary, counts


def report(folder, out):
    meta, rows = predictions(folder)
    results, all_rows = {}, []
    for lang, group in rows.items():
        results[lang], counts = score(lang, group)
        all_rows.extend(counts)
    if out.exists():
        raise FileExistsError(out)
    hist = Counter((r["lang"], r["sample"], r["reference"], r["final"]) for r in all_rows)
    data = dict(meta, results=results)
    with TemporaryDirectory(dir=out.parent) as tmp:
        root = Path(tmp)
        (root / "results.json").write_text(json.dumps(data, indent=2) + "\n")
        speakers = list(kaldi_breakdown.summarize(all_rows))
        with (root / "speakers.csv").open("w", newline="") as f:
            table = csv.DictWriter(f, fieldnames=list(speakers[0]), lineterminator="\n")
            table.writeheader()
            table.writerows(speakers)
        with (root / "histogram.csv").open("w", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(["lang", "sample", "reference", "edits", "recordings"])
            writer.writerows((*key, count) for key, count in sorted(hist.items()))
        root.rename(out)
    return data


def summary(data):
    """Show full-split corpus rates and the measured setup and cache sizes."""
    rows = []
    for lang, split in (("en", "LibriSpeech test-clean"), ("zh", "AISHELL-1 test")):
        result = data["results"][lang]
        counts = result["all"]
        rate = f"{counts['error_rate']:.2%} {result['metric']}"
        n = counts["recordings"]
        rows.append(f"{rate:<13}{split:<25}{n:,} {'WAV' if n == 1 else 'WAVs'}")
    lines = f"{data['lines']:,} lines"
    setup = f"{data['package_bytes'] / 1e6:.2f} MB"
    rows.append("")
    rows.append(f"{lines:<13}ASR decoder on Kaldi + OpenFst")
    rows.append(f"{setup:<13}setup package → {data['cache_bytes'] / 1e6:.1f} MB cache")
    return "\n".join(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    print(summary(report(**vars(parser.parse_args()))))
