"""Compare a restored bilingual package against the frozen full-size recognizer.

Run python -m experiments.asr.small_eval en --base runs/small/kaldi --output runs/en.csv
after restoring the package. Use zh --blend for both Mandarin acoustic fits.
Use --stage decode --work DIR to run the acoustic search first. --stage score
can then use new language tables, after verifying input and result file digests.
The decoder receives no references, corpus IDs, old lattices or original model files.
"""

import argparse
import csv
import json
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory

from . import (
    kaldi_audit,
    kaldi_breakdown,
    kaldi_charlm,
    kaldi_confirm,
    kaldi_decode,
    kaldi_full,
    kaldi_fusion,
    kaldi_refresh,
    kaldi_scale_decode,
    kaldi_score,
    kaldi_size,
)
from .kaldi_setup import BASE

HERE = Path(__file__).parent
PRIMARY = {"en": "variants/en/deep/expand", "zh": "context/zh"}
CONFIRM = {"en": ("deep", "single"), "zh": ("context", "blend")}


def _digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _inputs(models, data, nj):
    """Bind every acoustic search to the actual graph, SAT parameters and feature bytes."""
    paths = {
        name: data / name for name in ("wav.scp", "utt2spk", "spk2utt", "feats.scp", "cmvn.scp")
    }
    for name in ("feats.scp", "cmvn.scp"):
        for line in (data / name).read_text().splitlines():
            ark, offset = line.split(maxsplit=1)[1].rsplit(":", 1)
            if not Path(ark).is_absolute() or not offset.isdecimal():
                raise ValueError("Expected a local Kaldi feature archive")
            paths[ark] = Path(ark)
    for role, model in models.items():
        for name in (*kaldi_size.SAT_FILES, "graph_direct/HCLG.fst", "graph_direct/words.txt"):
            paths[f"{role}/{name}"] = model / "exp/sat" / name
    return {"nj": nj, "files": {key: _digest(path) for key, path in paths.items()}}


def _outputs(work, models, split, nj):
    results = {}
    for role in models:
        for suffix in ("", ".si"):
            folder = work / role / f"exp/sat/decode_direct_{split}{suffix}"
            if int((folder / "num_jobs").read_text()) != nj:
                raise ValueError("Incorrect job count")
            for j in range(1, nj + 1):
                names = [f"lat.{j}.gz"] if suffix else [f"lat.{j}.gz", f"trans.{j}"]
                for name in names:
                    path = folder / name
                    results[str(path.relative_to(work))] = _digest(path)
    return results


def _stage(model, root, data, split):
    """Each run gets private jobs, transforms and lattices, with no reference text."""
    root.mkdir(parents=True)
    paths = ["utils", "steps", "path.sh"]
    paths += [f"exp/sat/{name}" for name in (*kaldi_size.SAT_FILES, "graph_direct")]
    for name in paths:
        kaldi_refresh.link(model / name, root / name)
    kaldi_scale_decode.inputs(data, root / "data" / split)


def _predict(base, models, data, lang, split, work):
    # Rescoring can be repeated without reusing a language table or rewriting the first pass.
    with TemporaryDirectory(dir=work) as tmp:
        for role, model in models.items():
            root = Path(tmp) / role
            _stage(model, root, data, split)
            for suffix in ("", ".si"):
                name = f"exp/sat/decode_direct_{split}{suffix}"
                kaldi_refresh.link(work / role / name, root / name)
            for name in (
                ("data/lang_books", "data/lang_fourgram") if lang == "en" else (kaldi_charlm.OLD,)
            ):
                kaldi_refresh.link(model / name, root / name)
        primary = Path(tmp) / "primary"
        if lang == "en":
            return kaldi_full.gated(primary, split)
        cache = base.parent / "asr/kaldi_charlm"
        if "secondary" in models:
            return kaldi_charlm.blend(primary, Path(tmp) / "secondary", split, cache)
        return kaldi_charlm.predict(primary, split, cache)


def _groups(data, lang):
    """Replace the source IDs by anonymous speaker keys, with no transcript access."""
    ids = kaldi_audit._table(data / "id_map.tsv")
    if ids.keys() != kaldi_scale_decode.keys(data / "feats.scp"):
        raise ValueError("Missing speaker associations")
    keys, groups, seen = {}, {}, set()
    forward = []
    for utt, source in sorted(ids.items()):
        recording, natural = kaldi_audit.identify(lang, source)
        if recording in seen:
            raise ValueError("Repeated source recording")
        seen.add(recording)
        speaker = keys.setdefault(natural, f"session-{len(keys):04d}")
        groups.setdefault(speaker, []).append(utt)
        forward.append(f"{utt} {speaker}\n")
    return {
        "utt2spk": "".join(forward),
        "spk2utt": "".join(f"{s} {' '.join(v)}\n" for s, v in groups.items()),
    }


def _session_data(model, source, lang, work, *, reuse):
    """Batch CMVN and both fMLLR estimates may use all audio from the same speaker."""
    target = work / "session"
    groups = _groups(source, lang)
    if not reuse:
        target.mkdir(parents=True)
        for name in ("wav.scp", "feats.scp"):
            kaldi_refresh.link(source / name, target / name)
        for name, text in groups.items():
            (target / name).write_text(text)
        kaldi_fusion._run(
            model,
            'compute-cmvn-stats --spk2utt="ark:$1/spk2utt" "scp:$1/feats.scp" '
            '"ark,scp:$1/cmvn.ark,$1/cmvn.scp"',
            target.resolve(),
        )
    if any((target / k).read_text() != v for k, v in groups.items()) or any(
        not (target / k).samefile(source / k) for k in ("wav.scp", "feats.scp")
    ):
        raise ValueError("Changed session grouping or features")
    return target


def recognize(base, lang, split, work, *, blend=False, nj=8, stage="both", sessions=False):
    if lang not in PRIMARY or split not in ("confirm", "official") or nj < 1:
        raise ValueError("Expected a language, evaluation split and positive job count")
    if (blend and lang != "zh") or (split == "official" and nj != 8):
        raise ValueError("Only Mandarin supports --blend. Official runs require eight jobs")
    base = base.resolve()
    if base == BASE.resolve() or stage not in ("decode", "score", "both"):
        raise ValueError("Pass a restored model directory and a valid stage")
    data = BASE / lang / "data" / split
    models = {"primary": base / PRIMARY[lang]}
    if blend:
        models["secondary"] = base / "tree/zh"
    stamp = work / "decode.json"
    if sessions:
        data = _session_data(models["primary"], data, lang, work, reuse=stage == "score")
    record = {"lang": lang, "split": split, **_inputs(models, data, nj)}
    if sessions:
        record["protocol"] = "offline-speaker"
    if stage != "score":
        for role, model in models.items():
            root = work / role
            _stage(model, root, data, split)
            kaldi_decode.decode(root, "sat", "direct", split, sat=True, nj=nj)
        if _inputs(models, data, nj) != {"nj": nj, "files": record["files"]}:
            raise ValueError("Model or features changed during decode")
        record["results"] = _outputs(work, models, split, nj)
        stamp.write_text(json.dumps(record, indent=2) + "\n")
        if stage == "decode":
            return None
    else:
        record["results"] = _outputs(work, models, split, nj)
        if json.loads(stamp.read_text()) != record:
            raise ValueError("Changed models, features or lattices. Rerun the acoustic decode")
    return _predict(base, models, data, lang, split, work)


def _pair(rows, baseline, keys, field):
    """Enforce one-to-one coverage and equal denominators before reporting deltas."""
    old = {tuple(row[k] for k in keys): row for row in baseline}
    if not old or len(old) != len(baseline):
        raise ValueError("Missing or repeated baseline key")
    paired = []
    for row in rows:
        item = old.pop(tuple(row[k] for k in keys), None)
        if item is None or any(int(item[k]) != row[k] for k in ("reference", "clips") if k in row):
            raise ValueError("Unmatched baseline row, clip count or reference length")
        paired.append({**row, "full": int(item[field])})
    if old:
        raise ValueError("Incomplete comparison with baseline")
    return paired


def score(lang, split, hyps):
    if split == "official":
        scores = kaldi_breakdown.score(BASE, lang, hyps)
        rows = list(kaldi_breakdown.summarize(scores))
        with (HERE / f"kaldi-official-{lang}.csv").open() as f:
            return _pair(rows, list(csv.DictReader(f)), ("lang", "sample", "speaker"), "final")

    data = BASE / lang / "data" / split
    records = [r for r in kaldi_confirm.records() if r[2] == lang]
    mapping = kaldi_breakdown._check_tables(data, lang, split, records, require_features=True)
    if hyps.keys() != mapping.keys():
        raise ValueError("Incomplete predictions on confirmation data")
    rows = [
        {"lang": lang, "split": split, "id": key, "reference": n, "recognized": m, "final": e}
        for key, n, m, e in kaldi_score.compare(data, hyps, characters=lang == "zh")
    ]
    system, field = CONFIRM[lang]
    with (HERE / f"kaldi-{system}-{lang}-confirm.csv").open() as f:
        return _pair(rows, list(csv.DictReader(f)), ("lang", "split", "id"), field)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("lang", choices=PRIMARY)
    p.add_argument("--base", type=Path, required=True, help="Restored kaldi directory")
    p.add_argument("--split", choices=("confirm", "official"), default="confirm")
    p.add_argument("--blend", action="store_true", help="Use both Mandarin acoustic models")
    p.add_argument("--sessions", action="store_true", help="Offline batch adaptation per speaker")
    p.add_argument("--nj", type=int, default=8)
    p.add_argument("--work", type=Path, help="Keep the new decoder workspace for inspection")
    p.add_argument("--stage", choices=("decode", "score", "both"), default="both")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.stage != "both" and args.work is None:
        p.error("--work is required for separate stages")
    if args.stage != "decode" and args.output is None:
        p.error("--output is required when scoring")
    if args.output is not None:
        args.output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=args.output.parent if args.output else None) as tmp:
        work = (args.work or Path(tmp)).resolve()
        hyps = recognize(
            args.base,
            args.lang,
            args.split,
            work,
            blend=args.blend,
            nj=args.nj,
            stage=args.stage,
            sessions=args.sessions,
        )
        if hyps is None:
            print(f"Recorded {args.lang} {args.split} decode in {work}")
            return
        rows = score(args.lang, args.split, hyps)
        if args.sessions:
            for row in rows:
                row["protocol"] = "offline-speaker"
        csvfile = Path(tmp) / "rows.csv"
        with csvfile.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        csvfile.replace(args.output)

    n, old, new = (sum(r[k] for r in rows) for k in ("reference", "full", "final"))
    metric = "WER" if args.lang == "en" else "CER"
    print(
        f"{args.lang} {args.split} {len(hyps)} clips {metric} "
        f"full {old}/{n} ({old / n:.2%}), small {new}/{n} ({new / n:.2%}), "
        f"delta {(new - old) * 100 / n:+.2f} pp"
    )


if __name__ == "__main__":
    main()
