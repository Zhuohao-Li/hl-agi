"""Run one fixed bilingual system on all recordings, then score its nested blind subset.

Prepare kaldi_official --export and kaldi_blind first.
Recognition never receives the mapping to the historical score groups.
"""

import argparse
import csv
import fcntl
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from . import (
    kaldi_breakdown,
    kaldi_charlm,
    kaldi_control,
    kaldi_full,
    kaldi_paired,
    kaldi_recipe,
    kaldi_scale_decode,
    kaldi_variants,
)
from .kaldi_setup import BASE

# Selected on development data and frozen before the primary decodes and scoring.
ENGLISH = "deep"
MANDARIN = "context"
SPLIT = "official"
JOBS = 8


def decode(base, lang, stage, nj):
    if lang not in ("en", "zh") or nj < 1:
        raise ValueError("Expected en or zh and positive job count")
    shared = stage == "shared"
    kaldi_breakdown.verify_export(base, lang, require_features=None if shared else True)
    if shared:
        # MFCC dithering is job-order dependent. Regenerate even after a failed run.
        kaldi_recipe.features(base / lang, lang, SPLIT, nj)
        kaldi_breakdown.verify_export(base, lang, require_features=True)
    elif lang == "zh" and stage in ("primary", "companion"):
        system = MANDARIN if stage == "primary" else "tree"
        kaldi_scale_decode.decode(base, system, lang, SPLIT, nj, graphs="direct")
    elif lang == "en" and stage == "primary":
        root = kaldi_variants.transfer(base, "expand", ENGLISH, fourgram=True)
        kaldi_variants.direct(root, base / "en/data" / SPLIT, SPLIT, nj)
        kaldi_full.rescore(root, SPLIT, fourgram=True)
    else:
        raise ValueError("Unknown stage for this language")


def run(base, lang, stage, output):
    """Never score partial stages or mix features from separate runs."""
    models = {"shared": "seed", "primary": ENGLISH if lang == "en" else MANDARIN}
    if lang == "zh":
        models["companion"] = "tree"
    if lang not in ("zh", "en") or stage not in (*models, "score"):
        raise ValueError("Unknown stage for this language")
    data = base / lang / "data" / SPLIT
    marks = {s: data / f".{s}.complete" for s in models}

    def signature(s):
        h = sha256(f"{JOBS}:{models[s]}".encode())
        for name in ("wav.scp", "feats.scp", "cmvn.scp"):
            h.update((data / name).read_bytes())
        return h.hexdigest()

    # The two Mandarin branches may run concurrently. Shared preprocessing
    # and scoring need exclusive access to the full set of stages.
    with (data / ".lock").open("a") as lock:
        exclusive = stage in ("shared", "score")
        fcntl.flock(lock, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
        required = models if stage == "score" else (["shared"] if stage != "shared" else [])
        for s in required:
            if not marks[s].exists() or marks[s].read_text() != signature(s):
                raise ValueError(f"Rerun incomplete or mismatched {s} stage")
        if stage == "score":
            save(output, lang, report(base, lang))
            return
        with (data / f".{stage}.lock").open("a") as branch:
            fcntl.flock(branch, fcntl.LOCK_EX | fcntl.LOCK_NB)
            for path in marks.values() if stage == "shared" else [marks[stage]]:
                path.unlink(missing_ok=True)
            decode(base, lang, stage, JOBS)
            marks[stage].write_text(signature(stage))


def predict(base, lang, split):
    if lang == "zh":
        return kaldi_charlm.blend(base / MANDARIN / "zh", base / "tree/zh", split)
    if lang == "en":
        root = base / "variants/en" / ENGLISH / "expand"
        return kaldi_full.single(root, split)
    raise ValueError("Unknown language")


def report(base, lang):
    # Decode first. Corpus IDs and the identity of blind examples enter only now.
    current = predict(base, lang, SPLIT)
    baseline = kaldi_control.original(base, lang, JOBS)
    streams = kaldi_breakdown.checked_blind(base, lang, [("seed", baseline)])
    reference = kaldi_paired.paired(base / lang / "data/blind", streams, lang, "blind")
    rows = kaldi_breakdown.score(base, lang, current)
    blind = kaldi_breakdown.paired(rows, reference)
    return {"official": list(kaldi_breakdown.summarize(rows)), "blind": blind}


def save(output, lang, tables):
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as tmp:
        for name, rows in tables.items():
            path = Path(tmp) / f"{name}-{lang}.csv"
            with path.open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
            n = sum(row["reference"] for row in rows)
            errors = sum(row["final"] for row in rows)
            print(f"{lang} {name} {errors}/{n} ({errors / n:.2%})")
        for path in Path(tmp).iterdir():
            path.replace(output / path.name)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("lang", choices=("zh", "en"))
    p.add_argument("stage", choices=("shared", "primary", "companion", "score"))
    p.add_argument("--output", type=Path, default=Path("runs/official"))
    args = p.parse_args()
    run(BASE, args.lang, args.stage, args.output)
