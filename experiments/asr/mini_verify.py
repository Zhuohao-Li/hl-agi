"""Verify the isolated mini decoder on official per-WAV search archives and fresh WAVs."""

import argparse
import hashlib
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from . import kaldi_gate, kaldi_independent, small_assets, small_eval
from .mini.__main__ import PACKAGE, rescore

SOURCE = Path(__file__).with_name("mini")
# Complete pre-scoring token maps from the original, unmodified 9.36 MB decoder.
ORIGINAL = {
    "en": "bc23e65981d2ced89afe1657a9dfb6f351c9556d672b526b444916a76e984a88",
    "zh": "e6fd9f9bcd9a829ac5072c8070ce83a156ed90cba416712b3e35b4aff277620c",
}


def package(destination):
    """Bundle exactly the three runtime sources, including the embedded shell commands."""
    sources = {path.name: path.read_bytes() for path in sorted(SOURCE.glob("*.py"))}
    with ZipFile(destination, "x") as archive:
        for name, raw in sources.items():
            archive.writestr(ZipInfo(name), raw, compress_type=ZIP_DEFLATED, compresslevel=9)
    return {
        "lines": sum(len(value.splitlines()) for value in sources.values()),
        "source_bytes": sum(map(len, sources.values())),
        "zip_bytes": destination.stat().st_size,
        "zip_sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
    }


def compare(lang, cache, work, jobs=4, clips=64):
    cache, work = cache.resolve(), work.resolve()
    assets = small_assets.verify(cache, PACKAGE)
    model = cache / "kaldi" / small_eval.PRIMARY[lang]
    data = kaldi_independent.prepare(
        small_eval.BASE / lang / "data/official",
        work / "per-wav",
        model / "conf/mfcc.conf",
        pitch_config=model / "conf/pitch.conf" if lang == "zh" else None,
        native=cache / "native",
        reuse=True,
    )
    small_eval.verify_search({"primary": model}, data, lang, "official", work, 8)
    active = kaldi_gate.by_utterance(work / "primary", "official")
    # These two archived runs used SAT on every clip. Don't silently assume this elsewhere.
    if not active or not all(active.values()):
        raise ValueError("Expected the fully adapted per-WAV test archives")
    folder = work / "primary/exp/sat/decode_direct_official"
    shards = [folder / f"lat.{index}.gz" for index in range(1, 9)]
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        app = root / "mini.pyz"
        report = package(app)
        rows = rescore(cache, lang, shards, True, root)
        digest = hashlib.sha256(json.dumps(rows, sort_keys=True, ensure_ascii=False).encode())
        if rows.keys() != active.keys() or digest.hexdigest() != ORIGINAL[lang]:
            raise ValueError("Mini transcripts disagree with the original decoder")

        wavs = dict(line.split(maxsplit=1) for line in (data / "wav.scp").read_text().splitlines())
        keys = sorted(rows)
        if not 2 <= clips <= len(keys):
            raise ValueError("Select between two clips and the entire test split")
        chosen = [keys[i * (len(keys) - 1) // (clips - 1)] for i in range(clips)]

        def check(key):
            command = [sys.executable, "-I", app, cache, lang, wavs[key]]
            actual = subprocess.check_output(command, text=True, cwd=root)
            expected = (" " if lang == "en" else "").join(rows[key])
            if actual != expected + "\n":
                raise ValueError(f"End-to-end mismatch for {key}")

        with ThreadPoolExecutor(max_workers=jobs) as pool:
            list(pool.map(check, chosen))
    if assets != small_assets.verify(cache, PACKAGE):
        raise ValueError("The prepared cache changed during evaluation")
    counts = small_eval.score(lang, "official", rows)
    return dict(
        report,
        lang=lang,
        package=PACKAGE,
        cache=assets[0],
        token_map_sha256=digest.hexdigest(),
        matching_lattices=len(rows),
        matching_wavs=clips,
        edits=sum(r["final"] for r in counts),
        units=sum(r["reference"] for r in counts),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("lang", choices=("en", "zh"))
    cli.add_argument("cache", type=Path)
    cli.add_argument("work", type=Path)
    cli.add_argument("--jobs", type=int, default=4)
    cli.add_argument("--clips", type=int, default=64)
    print(json.dumps(compare(**vars(cli.parse_args())), indent=2))
