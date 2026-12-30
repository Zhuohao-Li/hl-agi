"""A fixed 36+36 development sample for Kaldi, one adaptation ID per clip.

AISHELL-1 dev (Beijing Shell Shell Technology, Apache 2.0) and LibriSpeech
dev-clean (V. Panayotov et al., CC BY 4.0). Use the dataset revisions pinned
by experiments.asr.sentences, but only their official validation partitions.
"""

import argparse
import json
import re
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError
from urllib.parse import urlencode

from . import aishell_train, holdout, kaldi_checkset, kaldi_data, libri_train, sentences

CACHE = sentences.CACHE.with_name("kaldi_validation")
TOTALS = {"zh": 14326, "en": 2703}
EARLIER = (*kaldi_checkset.EARLIER, kaldi_checkset, aishell_train, libri_train)
CORPUS_SHA256 = "157dcb72940368a6bcc4d4fe6a3c6985b90cd0d82560d6bc98849c01d32c021e"

# The viewer omits AISHELL file names. These are the stems of audio.path in
# data/validation-00000-of-00005.parquet through 00004, in manifest order.
# Each selected text was checked against its corresponding Parquet row.
_AISHELL = [
    "BAC009S0724W0339",
    "BAC009S0725W0376",
    "BAC009S0726W0424",
    "BAC009S0727W0458",
    "BAC009S0729W0123",
    "BAC009S0730W0166",
    "BAC009S0731W0195",
    "BAC009S0732W0238",
    "BAC009S0733W0282",
    "BAC009S0734W0323",
    "BAC009S0735W0375",
    "BAC009S0736W0428",
    "BAC009S0737W0468",
    "BAC009S0739W0139",
    "BAC009S0740W0169",
    "BAC009S0741W0205",
    "BAC009S0742W0246",
    "BAC009S0743W0290",
    "BAC009S0744W0328",
    "BAC009S0745W0380",
    "BAC009S0746W0419",
    "BAC009S0747W0482",
    "BAC009S0749W0168",
    "BAC009S0750W0229",
    "BAC009S0751W0277",
    "BAC009S0752W0323",
    "BAC009S0753W0359",
    "BAC009S0754W0394",
    "BAC009S0755W0429",
    "BAC009S0756W0466",
    "BAC009S0758W0122",
    "BAC009S0759W0157",
    "BAC009S0760W0201",
    "BAC009S0761W0227",
    "BAC009S0762W0258",
    "BAC009S0763W0294",
]


def _indices(total):
    return [(2 * i + 1) * total // 72 for i in range(36)]


_ZH_IDS = dict(zip(_indices(TOTALS["zh"]), _AISHELL, strict=True))


def _manifest() -> sentences.Manifest:
    """Take the midpoint of every equal bin. Never replace a failing row."""
    return [(lang, i) for lang, total in TOTALS.items() for i in _indices(total)]


def _fetch(directory, items, *, zh_ids=_ZH_IDS):
    lang, offset = items[0]
    dataset, config, revision, _ = sentences.SOURCES[lang]
    query = urlencode(
        {
            "dataset": dataset,
            "config": config,
            "split": "validation",
            "offset": offset,
            "length": items[-1][1] - offset + 1,
        }
    )
    raw, actual = sentences._get(f"{sentences.SERVER}/rows?{query}")
    page = json.loads(raw)
    if actual != revision or page["num_rows_total"] != TOTALS[lang]:
        raise ValueError(f"Unexpected validation split or revision for {dataset}")
    rows = {entry["row_idx"]: entry["row"] for entry in page["rows"]}
    prefix = f"{sentences.SERVER}/cached-assets/{dataset}/--/{revision}/--/{config}/validation"
    for _, index in items:
        row = rows[index]
        url = row["audio"][0]["src"]
        if not url.startswith(f"{prefix}/{index}/"):
            raise ValueError("Unexpected validation audio URL")
        key = zh_ids[index] if lang == "zh" else row["id"]
        if lang == "en" and not re.fullmatch(r"\d+-\d+-\d+", key):
            raise ValueError("Invalid LibriSpeech ID")
        data, _ = sentences._get(url)
        wav = directory / f"{lang}-{index:04d}.wav"
        if data.startswith(b"fLaC"):
            src = wav.with_suffix(".flac")
            src.write_bytes(data)
            sentences._decode(src, wav)
        elif data.startswith(b"RIFF"):
            wav.write_bytes(data)
        else:
            raise ValueError("Unknown validation audio format")
        meta = json.dumps({"id": key, "text": row["text"]}, ensure_ascii=False)
        wav.with_suffix(".json").write_text(meta, encoding="utf-8")


def _download(directory, manifest, *, zh_ids=_ZH_IDS):
    for batch in holdout._pages(manifest):
        for attempt in range(2):
            try:
                with TemporaryDirectory(dir=directory) as tmp:
                    work = Path(tmp)
                    _fetch(work, batch, zh_ids=zh_ids)
                    for lang, index in batch:
                        wav = work / f"{lang}-{index:04d}.wav"
                        for path in (wav, wav.with_suffix(".json")):
                            path.replace(directory / path.name)
                break
            except HTTPError as exc:
                if exc.code != 429 or attempt:
                    raise
                delay = exc.headers.get("Retry-After", "")
                time.sleep(int(delay) if delay.isdigit() else 300)


def prepare():
    sentences._prepare(CACHE, _manifest(), CORPUS_SHA256, _download)


def records() -> list[sentences.Record]:
    return sentences._load(CACHE, _manifest(), CORPUS_SHA256, "kaldi_validation")


def verify_disjoint():
    """Compare only IDs and decoded PCM against the existing local corpora."""
    rows = records()
    keys = {key for *_, key in rows}
    pcm = {sentences._pcm_digest(path) for path, *_ in rows}
    if min(len(keys), len(pcm)) != len(rows):
        raise ValueError("Duplicate validation ID or PCM")

    def check(path, key):
        if key in keys or sentences._pcm_digest(path) in pcm:
            raise ValueError(f"Validation ID or PCM overlaps an earlier sample: {key}")

    for source in EARLIER:
        for path, _, _, key in source.records():
            check(path, key)
    # Optional expanded training caches store each utterance under its source ID.
    for folder in ("aishell_more", "libri_more"):
        for path in CACHE.with_name(folder).glob("*.wav"):
            check(path, path.stem)
    return rows


def export(base: Path):
    rows = verify_disjoint()
    for lang in TOTALS:
        subset = (row for row in rows if row[2] == lang)
        items = [
            (path, text, f"validation-{lang}-{i:03d}", key)
            for i, (path, text, _, key) in enumerate(subset)
        ]
        size, speakers = kaldi_data.write_rows(lang, base / lang, "validation", items)
        print(f"{lang} validation {size} utterances, {speakers} independent speaker IDs")


def main():
    from .kaldi_setup import BASE

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    args = parser.parse_args()
    prepare()
    export(args.base)
    print("Verified validation SHA-256", CORPUS_SHA256)


if __name__ == "__main__":
    main()
