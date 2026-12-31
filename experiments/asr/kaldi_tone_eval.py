"""Compare one frozen tone rule to an unmodified single-tree Mandarin package.

Both systems see one set of utterance-specific transforms and lattices. Only
open the text column after both complete predictions have been checked.
"""

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

from . import kaldi_charlm, kaldi_f0, kaldi_f0_fit, kaldi_gate, kaldi_independent, small_eval
from . import kaldi_tone_dev as dev
from .speech import edits

SPLIT = "tone"
FIELDS = ("id", "reference", "baseline", "tone", "changed", "adapted")


def inputs(root, recordings):
    """Keep IDs and reference data out of the search. One speaker key per clip."""
    root.mkdir(exist_ok=True)
    paths = {}
    ids = {}
    speakers = {}
    for i, (original, audio) in enumerate(recordings.items()):
        speaker = f"clip{i:04}"
        clip = f"{speaker}-{i:06}"
        paths[clip] = str(audio.resolve(strict=True))
        ids[clip] = original
        speakers[clip] = speaker
    tables = {
        "wav.scp": paths,
        "utt2spk": speakers,
        "spk2utt": {s: k for k, s in speakers.items()},
    }
    if any(p.name not in tables or p.is_symlink() for p in root.iterdir()):
        raise ValueError("Expected a dedicated audio index")
    for name, table in tables.items():
        path = root / name
        if path.exists():
            if kaldi_independent._table(path) != table:
                raise ValueError("Changed tone recording order or path")
        else:
            kaldi_independent._write(path, table)
    return ids


def predict_pair(model, cache, asset):
    gate = kaldi_gate.by_utterance(model, SPLIT)
    before, after = {}, {}
    with TemporaryDirectory() as tmp:
        for applied in sorted(set(gate.values())):
            tag = f"decode_direct_{SPLIT}" + ("" if applied else ".si")
            archive = kaldi_charlm.rescore(
                model, model / "exp/sat" / tag, Path(tmp) / f"{tag}.ark", cache
            )
            plain = kaldi_charlm.decode(model, archive)
            proposal = plain
            if applied:
                control, proposal = kaldi_f0.decode(model, SPLIT, archive, asset, compare=True)
                if control != plain:
                    raise ValueError("Baseline and unmodified posterior leaders differ")
            if not gate.keys() == plain.keys() == proposal.keys():
                raise ValueError("Incomplete tone comparison")
            for key, active in gate.items():
                if active == applied:
                    before[key], after[key] = plain[key], proposal[key]
    return before, after, gate


def compare(root, ids, before, after, gate):
    if not ids.keys() == before.keys() == after.keys() == gate.keys():
        raise ValueError("Prediction coverage differs from the recording inventory")
    by_id = {v: before[k] for k, v in ids.items()}
    if len(by_id) != len(ids):
        raise ValueError("Duplicate recording ID")
    refs = dev.references(root, by_id)
    return [
        (
            key,
            len(refs[key]),
            edits(refs[key], before[k]),
            edits(refs[key], after[k]),
            int(before[k] != after[k]),
            int(gate[k]),
        )
        for k, key in ids.items()
    ]


def evaluate(root, app, work, asset, jobs=4, *, reuse=False):
    root, base = root.resolve(), work.resolve() / "kaldi"
    cache = base.parent / "asr/kaldi_charlm"
    blend, release = small_eval._release(app, base, "zh", False, False)
    if jobs < 1 or blend or (cache / "tone.bin").exists():
        raise ValueError("Use a positive job count and an unmodified Mandarin single-tree app")
    if small_eval._digest(asset) != kaldi_f0_fit.PRESET:
        raise ValueError("Expected the frozen Mandarin duration preset")
    models = {"primary": base / small_eval.PRIMARY["zh"]}
    model = models["primary"]
    kaldi_f0.parameters(model / kaldi_charlm.OLD, asset)
    source = root / "inputs"
    ids = inputs(source, dev.verify(root))
    search = root / "decoding"
    if not reuse:
        small_eval._search(base, source, "zh", SPLIT, search, jobs, "decode", per_wav=True)
    data = kaldi_independent.prepare(
        source,
        search / "per-wav",
        model / "conf/mfcc.conf",
        pitch_config=model / "conf/pitch.conf",
        native=small_eval._native(model, "zh"),
        reuse=True,
    )
    small_eval.verify_search(models, data, "zh", SPLIT, search, jobs)
    with small_eval.rescoring(models, data, "zh", SPLIT, search) as tmp:
        pair = predict_pair(tmp / "primary", cache, asset)
    small_eval.verify_search(models, data, "zh", SPLIT, search, jobs)
    if (blend, release) != small_eval._release(app, base, "zh", False, False) or small_eval._digest(
        asset
    ) != kaldi_f0_fit.PRESET:
        raise ValueError("Changed application, cache or tone preset")
    return compare(root, ids, *pair)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "app", "work", "asset", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--reuse", action="store_true", help="Verify and reuse the acoustic search")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output path")
    rows = evaluate(args.root, args.app, args.work, args.asset, args.jobs, reuse=args.reuse)
    with args.output.open("x", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(FIELDS)
        writer.writerows(rows)
    totals = {name: sum(row[i] for row in rows) for i, name in enumerate(FIELDS[1:], 1)}
    print(len(rows), "recordings", totals)
