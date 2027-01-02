"""Decode both official WAV directories directly with the published 570-line program.

Every run starts in an empty directory. There is no path for an existing search,
feature archive, prediction file or reference transcript.
"""

import argparse
import hashlib
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from . import small_assets

COUNTS = {"en": 2620, "zh": 7176}
RELEASE = "7ef249f9485a0b16b91b63bf5ff2740ec14f85dcab776d504cf39b95c7cbab50"
RUNNER = "941cc1b41cbaf8c2bc6b63cae137adf8ce8fceda99a564918a20a4fa3ec9729e"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inventory(app, package, cache):
    if digest(app) != RUNNER or digest(package) != RELEASE:
        raise ValueError("Expected the tested mini zipapp and 9,362,913-byte setup file")
    source = Path(__file__).with_name("mini")
    files = {p.name: p.read_bytes() for p in source.glob("*.py")}
    with ZipFile(app) as archive:
        if {name: archive.read(name) for name in archive.namelist()} != files:
            raise ValueError("Mini sources do not match the zipapp")
    key, sizes = small_assets.verify(cache, RELEASE)
    return {
        "runner_sha256": RUNNER,
        "runner_bytes": app.stat().st_size,
        "lines": sum(len(contents.splitlines()) for contents in files.values()),
        "package_sha256": RELEASE,
        "package_bytes": package.stat().st_size,
        "cache_sha256": key,
        "cache_bytes": sizes.total(),
    }


def inputs(wavs):
    items = []
    for lang, n in COUNTS.items():
        root = wavs / lang
        paths = [root / f"{i:04d}.wav" for i in range(n)]
        if set(paths) != set(root.glob("*.wav")):
            raise ValueError(f"Expected exactly {n} {lang} WAVs")
        items.extend((lang, i, path) for i, path in enumerate(paths))
    return items


def decode(app, cache, item):
    lang, index, wav = item
    before = digest(wav)
    start = time.monotonic()
    with TemporaryDirectory() as private:
        output = subprocess.run(
            [sys.executable, "-IB", app, cache, lang, wav],
            cwd=private,
            text=True,
            capture_output=True,
            check=True,
        )
    if before != digest(wav) or output.stdout.count("\n") != 1 or not output.stdout.endswith("\n"):
        raise ValueError("Changed WAV or invalid output")
    return {
        "lang": lang,
        "index": index,
        "wav": before,
        "text": output.stdout[:-1],
        "seconds": round(time.monotonic() - start, 4),
    }


def run(app, package, cache, wavs, out, jobs):
    app, cache = app.resolve(), cache.resolve()
    meta = inventory(app, package, cache)
    pending = inputs(wavs.resolve())
    out.mkdir()
    (out / "start.json").write_text(json.dumps(meta, indent=2) + "\n")
    start = time.monotonic()
    failed = []
    result = out / "predictions.jsonl"
    with result.open("x") as stream, ThreadPoolExecutor(max_workers=jobs) as pool:
        for attempt in range(3):
            tasks = {pool.submit(decode, app, cache, item): item for item in pending}
            failed = []
            for done, future in enumerate(as_completed(tasks), 1):
                try:
                    row = future.result()
                except (OSError, ValueError, subprocess.CalledProcessError) as exc:
                    bad = tasks[future]
                    failed.append(bad)
                    reason = getattr(exc, "stderr", None) or str(exc)
                    print("Failed", *bad[:2], reason[-350:], flush=True)
                    continue
                print(json.dumps(row, ensure_ascii=False), file=stream, flush=True)
                if done % 100 == 0 or done == len(tasks):
                    print(
                        attempt,
                        done,
                        len(tasks),
                        len(failed),
                        round(time.monotonic() - start),
                        flush=True,
                    )
            if not failed:
                break
            pending = failed
    if failed or meta != inventory(app, package, cache):
        raise RuntimeError("Incomplete decode or modified runtime")
    meta.update(counts=COUNTS, predictions_sha256=digest(result), jobs=jobs)
    (out / "complete.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("app", "package", "cache", "wavs", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--jobs", type=int, default=8)
    run(**vars(parser.parse_args()))
