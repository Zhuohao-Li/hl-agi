"""Audit the actual Kaldi seed and scale training exports against every official sample.

Offline by default. Use --verify-paths with curl and PyArrow to verify the AISHELL-1
test file names against the revision in sentences.SOURCES. No recognition output
or language model is involved. Speaker identity means the source corpus code.
"""

import argparse
import re
from hashlib import sha256
from pathlib import Path
from typing import NamedTuple

from . import (
    aishell_more,
    aishell_train,
    kaldi_blind,
    kaldi_setup,
    kaldi_validation,
    libri_more,
    libri_train,
    sentences,
)

# AISHELL-1, Beijing Shell Shell Technology (Apache 2.0, https://www.openslr.org/33/).
# The viewer exposes test row numbers, not file names. Store the missing W numbers
# per speaker to recover the true IDs for all 7,176 rows of the three test shards.
_MISSING = {
    "S0764": "182 241 286 337 481",
    "S0765": "259 263 264 271 276 302 316 318 319 320 322 324 336 400",
    "S0766": (
        "254 255 256 258 259 261 264 265 266 267 272 274 275 276 277 278 279 280 "
        "281 282 283 284 286 289 290 291 292 295 297 298 300 301 302 338 429"
    ),
    "S0767": (
        "253 255 256 257 258 259 261 262 263 267 268 275 279 280 281 283 286 299 302 405 413 427"
    ),
    "S0768": "256 257 258 270 302 304 306 429",
    "S0769": "268 270 272 275 281 282 305 307 316 317 328 333 335 414",
    "S0770": (
        "262 266 269 273 275 277 278 281 286 287 288 289 294 295 296 301 302 303 321 354 394 418"
    ),
    "S0901": "258 260 297 298 331 366 371",
    "S0902": "256 265 268 273 276 284 286 294 300 301 304 329",
    "S0903": "291 378",
    "S0904": "294 300 309 410 415 419 427",
    "S0905": "259 260 272 278 286 291 301 305 409 414 415 416 473 474 476",
    "S0906": (
        "255 264 275 276 280 285 288 289 293 296 301 351 352 381 382 403 417 435 440 442 462 495"
    ),
    "S0907": (
        "255 256 257 260 267 276 284 285 288 289 292 293 296 299 334 338 348 349 "
        "370 371 407 426 436 438 473"
    ),
    "S0908": (
        "257 260 263 271 276 278 279 282 285 289 290 291 294 295 296 300 336 371 372 390 394 403"
    ),
    "S0912": (
        "166 255 262 263 265 266 267 268 270 271 272 273 274 275 276 277 283 284 "
        "288 289 294 295 296 297 298 300 301 314 315 318 329 334 391 413 421 424 "
        "425 426 427 456"
    ),
    "S0913": "253 256 257 273 276 287 290 292 350 352 353 443",
    "S0914": "147 253 269 274 275 281 282 283 289 295 299 313 315 384",
    "S0915": "165 173 183 262 280 282 285 294 359 370 373 422",
    "S0916": "146 256 258 259 262 267 269 283 285 293 337 376 451 469",
}
_AISHELL = tuple(
    f"BAC009{speaker}W{i:04d}"
    for speaker, omitted in _MISSING.items()
    for i in sorted(set(range(121, 496)) - set(map(int, omitted.split())))
)
_PATH_SHA256 = "cde0b5f294d06a5c516f61983d5cc896336ca1ba0e08de62fa17bfc9ca63c2d1"


def verify_paths():
    """Optional online check. Project only the audio path field from the public metadata."""
    from . import speakers

    keys = tuple(
        Path(row["path"]).stem
        for shard in enumerate(speakers._SIZES)
        for row in speakers._shard(shard).column("audio").to_pylist()
    )
    if keys != _AISHELL:
        raise ValueError("AISHELL-1 audio path order changed")


def identify(lang, key):
    if lang == "zh" and re.fullmatch(r"zh-[0-9]{4}", key):
        index = int(key[3:])
        if index >= len(_AISHELL):
            raise ValueError(f"Unknown AISHELL-1 test row {index}")
        key = _AISHELL[index]
    pattern = {"zh": r"BAC009(S[0-9]{4})W[0-9]{4}", "en": r"([0-9]+)-[0-9]+-[0-9]+"}
    match = re.fullmatch(pattern[lang], key)
    if not match:
        raise ValueError(f"Invalid {lang} recording ID {key}")
    return key, match[1]


class Inventory(NamedTuple):
    ids: set[str]
    pcm: set[str]
    speakers: set[str]

    def counts(self):
        return tuple(map(len, self))

    def overlap(self, other):
        return tuple(len(a & b) for a, b in zip(self, other, strict=True))


def inventory(lang, rows):
    result = Inventory(set(), set(), set())
    for path, original in rows:
        key, speaker = identify(lang, original)
        pcm = sentences._pcm_digest(path)
        if key in result.ids or pcm in result.pcm:
            raise ValueError(f"Repeated recording ID or PCM at {key}")
        result.ids.add(key)
        result.pcm.add(pcm)
        result.speakers.add(speaker)
    if not result.ids:
        raise ValueError("Empty audio inventory")
    return result


def _table(path):
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        key, value = line.split(maxsplit=1)
        if key in rows:
            raise ValueError(f"Duplicate utterance in {path}")
        rows[key] = value
    return rows


def exported(directory, lang, available):
    """Resolve the exact recordings retained by Kaldi. Never execute wav.scp entries."""
    wav, ids, speakers = (_table(directory / name) for name in ("wav.scp", "id_map.tsv", "utt2spk"))
    if not wav.keys() == ids.keys() == speakers.keys():
        raise ValueError(f"Inconsistent utterance keys in {directory}")
    feats = directory / "feats.scp"
    if feats.exists() and _table(feats).keys() != wav.keys():
        raise ValueError(f"Inconsistent feature keys in {directory}")
    for utterance, key in ids.items():
        path = Path(wav[utterance])
        if available.get(key) != path or identify(lang, key)[1] != speakers[utterance]:
            raise ValueError(f"Unknown recording or incorrect speaker for {utterance}")
    return inventory(lang, ((Path(wav[u]), key) for u, key in ids.items()))


def _combined(parts):
    all_rows = Inventory(set(), set(), set())
    for name, rows in parts.items():
        ids, pcm, _ = all_rows.overlap(rows)
        if ids or pcm:
            raise ValueError(f"Repeated evaluation sample in {name}: {ids} IDs, {pcm} PCM")
        for union, values in zip(all_rows, rows, strict=True):
            union.update(values)
    return all_rows


def audit(lang, base=kaldi_setup.BASE, *, scale=True):
    """Return train and evaluation inventories, failing on any training leakage."""
    if sha256("\n".join(_AISHELL).encode()).hexdigest() != _PATH_SHA256:
        raise ValueError("AISHELL-1 test IDs changed")
    original, extra = {"zh": (aishell_train, aishell_more), "en": (libri_train, libri_more)}[lang]
    source = original.records()
    held = source[-1][2]
    paths = {key: path for path, _, _, key in source}
    root = base / lang / "data"
    seed = exported(root / "train", lang, paths)
    dev = exported(root / "dev", lang, paths)
    if dev.speakers != {held} or len(dev.ids) != 12:
        raise ValueError("Unexpected development recordings")
    if seed.ids != {key for _, _, speaker, key in source if speaker != held}:
        raise ValueError("Seed differs from the original non-development training sample")
    training = {"seed": seed}
    if scale:
        additions = {key: path for path, _, _, key in extra.records()}
        if paths.keys() & additions.keys():
            raise ValueError("Duplicate source ID in training extension")
        expanded = exported(base / "scale" / lang / "data/train", lang, paths | additions)
        if not seed.ids < expanded.ids:
            raise ValueError("Scale must include all seed recordings and new audio")
        training["scale"] = expanded

    parts = {}
    for module in (*kaldi_blind.EARLIER, kaldi_blind, kaldi_validation):
        name = module.__name__.split(".")[-1].removeprefix("kaldi_")
        rows = ((path, key) for path, _, language, key in module.records() if language == lang)
        parts[name] = inventory(lang, rows)
    official = _combined(parts)
    parts["dev"] = dev
    evaluated = _combined(parts)
    for name, train in training.items():
        overlap = train.overlap(evaluated)
        if any(overlap):
            raise ValueError(f"{lang} {name} overlaps evaluation (IDs, PCM, speakers): {overlap}")
    return training, parts, official


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=kaldi_setup.BASE)
    parser.add_argument("--lang", choices=("zh", "en"))
    parser.add_argument("--seed-only", action="store_true")
    parser.add_argument("--verify-paths", action="store_true")
    args = parser.parse_args()
    if args.verify_paths:
        verify_paths()
    print("lang split IDs PCM natural_speakers   intersections (IDs, PCM, natural_speakers)")
    for lang in [args.lang] if args.lang else ["zh", "en"]:
        training, parts, official = audit(lang, args.base, scale=not args.seed_only)
        for name, train in training.items():
            print(lang, name, *train.counts())
        for name, subset in {**parts, "official": official}.items():
            overlaps = [f"{label}={subset.overlap(train)}" for label, train in training.items()]
            print(lang, name, *subset.counts(), *overlaps)
        earlier = _combined(
            {k: v for k, v in parts.items() if k not in ("dev", "blind", "validation")}
        )
        print(lang, "blind vs previous test samples", parts["blind"].overlap(earlier))


if __name__ == "__main__":
    main()
