"""Expand the two SAT training sets in a separate workspace, keeping the original systems."""

import argparse
import hashlib
import wave
from pathlib import Path

from . import kaldi_data, kaldi_recipe, kaldi_refresh, kaldi_setup
from .speech import tokens

BASE = kaldi_setup.BASE
HELD = {"zh": "S0723", "en": "460"}


def select(lang, earlier, extra, vocabulary):
    """Reject repeated IDs, speaker leakage and empty labels. Skip unpronounceable additions."""
    rows = []
    seen = set()
    skipped = 0
    for original, records in [(True, earlier), (False, extra)]:
        for path, text, speaker, key in records:
            if speaker == HELD[lang] or key in seen:
                raise ValueError(f"Development speaker or duplicate recording: {key}")
            seen.add(key)
            words = tokens(text, lang)
            if not words:
                raise ValueError(f"Empty label: {key}")
            if not vocabulary.issuperset(words):
                if original:
                    raise ValueError(f"Seed recording lost a pronunciation: {key}")
                skipped += 1
                continue
            rows.append((path, text, speaker, key))
    if len(rows) <= len(earlier):
        raise ValueError("No usable additional audio")
    return rows, skipped


def prepare(base, lang):
    if lang == "en":
        from .libri_more import records
    else:
        from .aishell_more import records
    root = kaldi_refresh.workspace(base, lang)
    vocabulary = {s.split()[0] for s in (root / "data/lang/words.txt").read_text().splitlines()}
    original = kaldi_data._rows(lang, "train")
    rows, skipped = select(lang, original, records(), vocabulary)
    frames = 0
    manifest = hashlib.sha256()
    for path, text, speaker, key in rows:
        with wave.open(str(path), "rb") as wav:
            if wav.getparams()[:3] != (1, 2, 16000):
                raise ValueError(f"Expected mono 16 kHz PCM16 audio: {path}")
            frames += wav.getnframes()
        manifest.update(f"{speaker}\t{key}\t{text}\n".encode())
    stamp = root / "train.sha256"
    digest = manifest.hexdigest() + "\n"
    if stamp.exists() and stamp.read_text() != digest:
        raise ValueError("Existing model uses a different training manifest")
    n, speakers = kaldi_data.write_rows(lang, root, "train", rows)
    stamp.write_text(digest)
    print(
        f"{lang}: {len(original)} original + {n - len(original)} extra, {skipped} skipped for lexicon, "
        f"{speakers} speakers, {frames / 16000 / 3600:.4f} hours, {digest.strip()}",
        flush=True,
    )
    return root


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("lang", choices=HELD)
    p.add_argument("stage", choices=("prepare", "align", "fit", "all"))
    p.add_argument("--base", type=Path, default=BASE)
    p.add_argument("--nj", type=int, default=6)
    args = p.parse_args()
    base = args.base.resolve()
    root = base / "scale" / args.lang
    if args.nj < 1:
        p.error("Expected positive number of jobs")
    if args.stage in ("prepare", "all"):
        prepare(base, args.lang)
        kaldi_recipe.features(root, args.lang, "train", args.nj)
    if args.stage in ("align", "all"):
        kaldi_refresh.align(root, args.nj)
    if args.stage in ("fit", "all"):
        kaldi_refresh.fit(root)


if __name__ == "__main__":
    main()
