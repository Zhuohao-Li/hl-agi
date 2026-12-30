"""Explore fixed reranking alternatives on development audio only."""

import argparse
import csv
import sys
from pathlib import Path

from . import (
    kaldi_compare,
    kaldi_context,
    kaldi_fusion,
    kaldi_gate,
    kaldi_score,
    kaldi_spell,
    kaldi_tone,
)
from .kaldi_scale_decode import SYSTEMS, directory
from .kaldi_setup import BASE

DEVELOPMENT = ("dev", "validation")


def mandarin(root, split, index):
    def predict(lm, params):
        return kaldi_compare.predict(root, "zh", split, lm, params)

    direct = predict("direct", (12, 0, 0))
    dense = predict("dense", (12, -0.5, 0))
    words = predict("words", (15, 0, 0))
    vote = kaldi_compare.combine(direct, words, dense)
    context = kaldi_context.predict(root, split)
    for name, hyps in [
        ("direct", direct),
        ("dense", dense),
        ("words", words),
        ("vote", vote),
        ("context", context),
    ]:
        yield name, hyps
        yield f"{name}_spell", {k: kaldi_spell.correct(tokens, index) for k, tokens in hyps.items()}
    yield "direct18", predict("direct", (18, 0, 0))
    yield "tone", kaldi_tone.predict(root, split)
    with kaldi_fusion.session(root, split) as engine:
        for first, name in ((True, "first"), (False, "adapted")):
            src = kaldi_fusion.Source(root, "direct", 18, 1.5, first_pass=first)
            yield name, engine.blend({src: 1})
    yield "gate", kaldi_gate.predict(root, split)


def english(root, split, full):
    with kaldi_fusion.session(root, split) as fusion:
        yield "pair", fusion.predict(large=True)
        for primary in ("large_direct", "full") if full else ("large_direct",):
            for wip in (0, -1.5):
                for weight in (0.5, 0.7, 0.9, 1):
                    yield (
                        f"{primary}_{weight}_{wip}",
                        fusion.mix(primary=primary, weight=weight, penalty=wip),
                    )


def calibrated(root, lang, split, primary, companion=None):
    """Keep one pronunciation graph fixed as the acoustic family changes."""
    src = kaldi_fusion.Source
    with kaldi_fusion.session(root, split) as engine:
        for lmwt in (12, 15, 18, 21) if lang == "zh" else (9, 12, 15, 18):
            for temp in (1, 1.5):
                sat = {src(root, primary, lmwt, temp): 1}
                if companion:
                    sat[src(companion, primary, lmwt, temp)] = 1
                name = f"{primary}_lm{lmwt}_t{temp}"
                yield name, engine.blend(sat)
                if lang == "en":
                    vox = {src(root, graph): len(sat) / 2 for graph in ("vox", "adapt")}
                    yield name + "_vox", engine.blend(sat | vox)


def trial(base, system, lang, split, *, full=False, calibrate=None, companion=None):
    if split not in DEVELOPMENT:
        raise ValueError("Tuning is limited to dev and validation")
    root = directory(base, system, lang)
    if companion and (not calibrate or companion == system):
        raise ValueError("A second acoustic fit requires calibration and a different system")
    if calibrate:
        if full or (lang == "zh" and calibrate != "direct"):
            raise ValueError("Choose a single calibration graph available in this language")
        other = directory(base, companion, lang) if companion else None
        candidates = calibrated(root, lang, split, calibrate, other)
    elif lang == "en":
        candidates = english(root, split, full)
    else:
        candidates = mandarin(root, split, kaldi_spell.build())
    data = base / lang / "data" / split
    for name, outputs in candidates:
        if companion:
            name += f"_with_{companion}"
        rows = kaldi_score.compare(data, outputs, characters=lang == "zh")
        yield (
            lang,
            split,
            system,
            name,
            len(rows),
            sum(r[1] for r in rows),
            sum(r[2] for r in rows),
            sum(r[3] for r in rows),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lang", choices=("zh", "en"))
    parser.add_argument("system", choices=SYSTEMS)
    parser.add_argument("split", choices=DEVELOPMENT)
    parser.add_argument("--full", action="store_true", help="Also compare exact LM replacement")
    parser.add_argument("--calibrate", choices=("direct", "large_direct", "full", "fourgram"))
    parser.add_argument("--companion", choices=SYSTEMS, help="Average two acoustic fits")
    parser.add_argument("--base", type=Path, default=BASE)
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        ("lang", "split", "system", "method", "rows", "reference", "recognized", "edits")
    )
    for row in trial(**vars(args)):
        writer.writerow(row)
        sys.stdout.flush()


if __name__ == "__main__":
    main()
