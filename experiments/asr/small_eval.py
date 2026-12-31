"""Compare a restored bilingual package against the frozen full-size recognizer.

Run python -m experiments.asr.small_eval en --base runs/small/kaldi --output runs/en.csv
after restoring the package. Use zh --blend for both Mandarin acoustic fits.
Use --split validation to check a second development sample without a full-size comparator.
Use --stage decode --work DIR to run the acoustic search first. --stage score
can then use new language tables, after verifying input and result file digests.
Use --per-wav on isolated audio to match the feature extraction of separate listen calls.
Use --package APP to check the release key and decoder sources, select the packaged
Mandarin mode and record the file digest and total bytes alongside the scores.
The decoder receives no references, corpus IDs, old lattices or original model files.
"""

import argparse
import csv
import json
from collections import Counter
from contextlib import contextmanager
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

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
    kaldi_validation,
)
from .kaldi_setup import BASE

HERE = Path(__file__).parent
SPLITS = ("validation", "confirm", "official")
PRIMARY = {"en": "variants/en/deep/expand", "zh": "context/zh"}
CONFIRM = {"en": ("deep", "single"), "zh": ("context", "blend")}

# Earlier search records bound HCLG but omitted its grammar and silence IDs.
# Recover these hashes only for the three graphs in the verified V5 archive.
_ZH_INPUTS = (
    "3917ed0ffa23dd81aab63d6175f86d2e00f3d1c3f266074e8c1994840d7c08ef",
    "fa186b3f41f78c3c3ea46b78beedee11e22bf75b9ba6dd8bdda19b74fd238e12",
)
_V5_INPUTS = {
    "c8c3d2ce11928a0f56bcefb87d1533974475dd967c6e9ea574adcf4bc2c67503": (
        "ab332f5da5818d9e8ed1652229410c25cee17aa630a6b2b4aba4b634e443dcd7",
        "8d99bf63ef15987b60950cfd42d9484d3a4b16e679cd355ac98b439bb8f16147",
    ),
    "f09492ae517f9fe986e462a2f9f5b350b67b10f115b3b9b72e65181a61f8851d": _ZH_INPUTS,
    "2619df1d0ac7dd909f45aa4885e212dce72ecb3dc3730a3c7aebb6191d49ef05": _ZH_INPUTS,
}


def _read_search(work):
    record = json.loads((work / "decode.json").read_text())
    files = record["files"]
    for role in ("primary", "secondary"):
        old = _V5_INPUTS.get(files.get(f"{role}/graph_direct/HCLG.fst"))
        grammar, silence = f"{role}/G.fst", f"{role}/graph_direct/phones/silence.csl"
        if old and grammar not in files and silence not in files:
            files[grammar], files[silence] = old
    return record


def _digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _native(primary, lang):
    """Locate the embedded decoder for this model, also during score-only verification."""
    release = primary.absolute().parents[len(Path(PRIMARY[lang]).parts)]
    marker = release / ".ready"
    if marker.is_file() and "native" in marker.read_text().split()[1:]:
        return release / "native"
    return None


def _inputs(models, data, nj, lang):
    """Bind every acoustic search to the actual graph, SAT parameters and feature bytes."""
    paths = {
        name: data / name for name in ("wav.scp", "utt2spk", "spk2utt", "feats.scp", "cmvn.scp")
    }
    if (data / "source.sha256").is_file():
        paths["source.sha256"] = data / "source.sha256"
    if native := _native(models["primary"], lang):
        from . import small_native

        for name in (small_native.BIN, small_native.LIB):
            paths[f"native/{name}"] = native / name
    for name in ("feats.scp", "cmvn.scp"):
        for line in (data / name).read_text().splitlines():
            ark, offset = line.split(maxsplit=1)[1].rsplit(":", 1)
            if not Path(ark).is_absolute() or not offset.isdecimal():
                raise ValueError("Expected a local Kaldi feature archive")
            paths[ark] = Path(ark)
    for role, model in models.items():
        for name in (*kaldi_size.SAT_FILES, "graph_direct/HCLG.fst", "graph_direct/words.txt"):
            paths[f"{role}/{name}"] = model / "exp/sat" / name
        graph = model / "exp/sat/graph_direct"
        old = model / ("data/lang_books" if lang == "en" else kaldi_charlm.OLD)
        # This is the LM subtracted from the search. The replacement LM can change.
        paths[f"{role}/G.fst"] = old / "G.fst"
        paths[f"{role}/graph_direct/phones/silence.csl"] = graph / "phones/silence.csl"
        if (old / "words.txt").read_bytes() != (graph / "words.txt").read_bytes():
            raise ValueError("First-pass grammar and graph vocabulary differ")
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


def _reranker(primary, candidate):
    """Keep the original first-pass costs, pronunciation paths and word IDs."""
    from . import small_graph

    old = primary / "data/lang_books"
    data = candidate.resolve() / PRIMARY["en"] / "data"
    for name in small_graph._FILES:
        if name != "G.fst" and _digest(old / name) != _digest(data / "lang_books" / name):
            raise ValueError(f"Reranking requires the same English lexicon: {name}")
    new = data / "lang_fourgram"
    if _digest(old / "words.txt") != _digest(new / "words.txt") or not (new / "G.carpa").is_file():
        raise ValueError("Mismatched or missing English reranking table")
    return new


@contextmanager
def rescoring(models, data, lang, split, work, *, rerank=None):
    # Rescoring can be repeated without reusing a language table or rewriting the first pass.
    with TemporaryDirectory(dir=work) as tmp:
        for role, model in models.items():
            root = Path(tmp) / role
            _stage(model, root, data, split)
            for suffix in ("", ".si"):
                name = f"exp/sat/decode_direct_{split}{suffix}"
                kaldi_refresh.link(work / role / name, root / name)
            if lang == "en":
                # Subtract the grammar actually used to generate these lattices.
                kaldi_refresh.link(model / "data/lang_books", root / "data/lang_books")
                replacement = _reranker(model, rerank) if rerank else model / "data/lang_fourgram"
                kaldi_refresh.link(replacement, root / "data/lang_fourgram")
            else:
                kaldi_refresh.link(model / kaldi_charlm.OLD, root / kaldi_charlm.OLD)
        yield Path(tmp)


def _predict(base, models, data, lang, split, work, rerank=None):
    with rescoring(models, data, lang, split, work, rerank=rerank) as tmp:
        primary = tmp / "primary"
        if lang == "en":
            return kaldi_full.gated(primary, split)
        cache = base.parent / "asr/kaldi_charlm"
        if "secondary" in models:
            return kaldi_charlm.blend(primary, tmp / "secondary", split, cache)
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


def _reuse_first_pass(previous, work, role, record):
    """Permit a new adaptation pass only over matching, intact first-pass lattices."""
    old = _read_search(previous)
    if any(old.get(k) != record.get(k) for k in ("lang", "split", "nj", "protocol")):
        raise ValueError("Incompatible first pass")
    if any(k.startswith("native/") and k not in record["files"] for k in old["files"]):
        raise ValueError("First-pass decoder mismatch")
    for key, digest in record["files"].items():
        if old["files"].get(key) != digest:
            raise ValueError("First-pass model or feature mismatch")
    folder = Path(role) / "exp/sat" / f"decode_direct_{record['split']}.si"
    if int((previous / folder / "num_jobs").read_text()) != record["nj"]:
        raise ValueError("Incorrect first-pass job count")
    for j in range(1, record["nj"] + 1):
        path = folder / f"lat.{j}.gz"
        if old["results"].get(str(path)) != _digest(previous / path):
            raise ValueError("First-pass lattice mismatch")
    kaldi_refresh.link(previous / folder, work / folder)


def _bases(models, sessions):
    if sessions:
        return {}
    bases = {}
    for role, model in models.items():
        graph = model / "exp/sat/graph_direct"
        if (graph / "basis.mat").is_file():
            bases[role] = _digest(graph / "basis.mat")
            if (graph / "refine").is_file():
                bases[f"{role}/refine"] = _digest(graph / "refine")
    return bases


def recognize(
    base,
    lang,
    split,
    work,
    *,
    blend=False,
    nj=8,
    stage="both",
    sessions=False,
    first_pass=None,
    per_wav=False,
    feature_cache=None,
):
    if lang not in PRIMARY or split not in SPLITS or nj < 1:
        raise ValueError("Expected a language, evaluation split and positive job count")
    if (blend and lang != "zh") or (split == "official" and nj != 8):
        raise ValueError("Only Mandarin supports --blend. Official runs require eight jobs")
    base = base.resolve()
    if base == BASE.resolve() or stage not in ("decode", "score", "both"):
        raise ValueError("Pass a restored model directory and a valid stage")
    if first_pass and (sessions or stage == "score"):
        raise ValueError("First-pass reuse requires a new isolated decode")
    data = BASE / lang / "data" / split
    return _search(
        base,
        data,
        lang,
        split,
        work,
        nj,
        stage,
        blend,
        sessions,
        first_pass,
        per_wav=per_wav,
        feature_cache=feature_cache,
    )


def _record(models, data, lang, split, nj, sessions):
    record = {"lang": lang, "split": split, **_inputs(models, data, nj, lang)}
    if sessions:
        record["protocol"] = "offline-speaker"
    if bases := _bases(models, sessions):
        record["basis"] = bases
    return record


def verify_search(models, data, lang, split, work, nj, *, sessions=False):
    """Check the same inputs, adaptation and both passes for scoring and calibration."""
    record = _record(models, data, lang, split, nj, sessions)
    record["results"] = _outputs(work, models, split, nj)
    if _read_search(work) != record:
        raise ValueError("Changed models, features or lattices. Rerun the acoustic decode")


def _search(
    base,
    data,
    lang,
    split,
    work,
    nj,
    stage,
    blend=False,
    sessions=False,
    first_pass=None,
    *,
    per_wav=False,
    feature_cache=None,
    rerank=None,
):
    """Share the reference-free search and provenance checks with dev-clean."""
    if rerank is not None and (lang != "en" or stage != "score" or split == "official"):
        raise ValueError("A separate reranker requires an English development score pass")
    models = {"primary": base / PRIMARY[lang]}
    if blend:
        models["secondary"] = base / "tree/zh"
    stamp = work / "decode.json"
    if feature_cache is not None and (not per_wav or first_pass is not None):
        raise ValueError("--feature-cache requires --per-wav without --first-pass")
    if per_wav:
        from . import kaldi_independent

        if sessions:
            raise ValueError("--per-wav requires isolated speech")
        if first_pass:
            kaldi_refresh.link(first_pass / "per-wav", work / "per-wav")
        if feature_cache is not None:
            kaldi_independent.verify(feature_cache)
            if stage != "score":
                kaldi_refresh.link(feature_cache, work / "per-wav")
            elif not feature_cache.samefile(work / "per-wav"):
                raise ValueError("Wrong independent feature cache")
        data = kaldi_independent.prepare(
            data,
            work / "per-wav",
            models["primary"] / "conf/mfcc.conf",
            pitch_config=models["primary"] / "conf/pitch.conf" if lang == "zh" else None,
            native=_native(models["primary"], lang),
            reuse=stage == "score" or first_pass is not None or feature_cache is not None,
        )
    if sessions:
        data = _session_data(models["primary"], data, lang, work, reuse=stage == "score")
    if stage != "score":
        record = _record(models, data, lang, split, nj, sessions)
        bases = record.get("basis", {})
        for role, model in models.items():
            root = work / role
            _stage(model, root, data, split)
            options = {"basis": True} if role in bases else {}
            if first_pass:
                _reuse_first_pass(first_pass, work, role, record)
                options["first_pass"] = True
            kaldi_decode.decode(root, "sat", "direct", split, sat=True, nj=nj, **options)
        if (
            _inputs(models, data, nj, lang)["files"] != record["files"]
            or _bases(models, sessions) != bases
        ):
            raise ValueError("Model or features changed during decode")
        record["results"] = _outputs(work, models, split, nj)
        stamp.write_text(json.dumps(record, indent=2) + "\n")
        if stage == "decode":
            return None
    else:
        verify_search(models, data, lang, split, work, nj, sessions=sessions)
    return _predict(base, models, data, lang, split, work, rerank)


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


def score(lang, split, hyps, *, histogram=None):
    if split == "official":
        scores = kaldi_breakdown.score(BASE, lang, hyps)
        rows = list(kaldi_breakdown.summarize(scores))
        with (HERE / f"kaldi-official-{lang}.csv").open() as f:
            paired = _pair(rows, list(csv.DictReader(f)), ("lang", "sample", "speaker"), "final")
        if histogram is not None:
            # Preserve enough information for exact matches and the unweighted
            # mean utterance error rate without retaining any test text or IDs.
            histogram.update((r["sample"], r["reference"], r["final"]) for r in scores)
        return paired

    data = BASE / lang / "data" / split
    sample = {"confirm": kaldi_confirm, "validation": kaldi_validation}[split]
    records = [r for r in sample.records() if r[2] == lang]
    mapping = kaldi_breakdown._check_tables(data, lang, split, records, require_features=True)
    if hyps.keys() != mapping.keys():
        raise ValueError(f"Incomplete predictions on {split} data")
    rows = [
        {"lang": lang, "split": split, "id": key, "reference": n, "recognized": m, "final": e}
        for key, n, m, e in kaldi_score.compare(data, hyps, characters=lang == "zh")
    ]
    if split == "validation":
        return rows
    system, field = CONFIRM[lang]
    with (HERE / f"kaldi-{system}-{lang}-confirm.csv").open() as f:
        return _pair(rows, list(csv.DictReader(f)), ("lang", "split", "id"), field)


def _distribution(histogram, lang, sessions):
    protocol = "offline-speaker" if sessions else "isolated"
    rows = []
    for (sample, n, errors), count in sorted(histogram.items()):
        if n < 1 or errors < 0 or count < 1:
            raise ValueError("Invalid utterance counts")
        rows.append(
            {
                "lang": lang,
                "protocol": protocol,
                "sample": sample,
                "reference": n,
                "errors": errors,
                "clips": count,
            }
        )
    total = histogram.total()
    if not total:
        raise ValueError("No scored recordings")
    exact = sum(c for (_, _, e), c in histogram.items() if not e)
    mean = sum(c * e / n for (_, n, e), c in histogram.items()) / total
    return rows, exact, mean


def _write_csv(path, rows):
    path.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        csvfile = Path(tmp) / "rows.csv"
        with csvfile.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        csvfile.replace(path)


def _release(app, base, lang, sessions, blend):
    """Bind an evaluation to the same program and acoustic branches as listen."""
    from . import small_run, small_source

    base = base.resolve()
    key, *flags = (base.parent / ".ready").read_text().split()
    if base.name != "kaldi" or lang not in flags or key != small_run._key(app):
        raise ValueError("Wrong package or language in evaluation workspace")
    with ZipFile(app) as archive:
        names = set(archive.namelist())
        if any(name.startswith("native/") for name in names) != ("native" in flags):
            raise ValueError("Inconsistent native speech tools")
        sealed = "experiments/asr/small_assets.py" in names
        if small_source.BLOCK in names or (
            small_source.INIT in names and archive.getinfo(small_source.INIT).file_size
        ):
            from . import small_source_pack

            small_source_pack.verify(archive)
            sealed = True
        single = "zh_graph/single" in names
        if lang == "zh" and (
            single != ("single-zh" in flags) or single == ("acoustic/tree.sat" in names)
        ):
            raise ValueError("Inconsistent Mandarin model selection")
        # The evaluation harness imports local Python modules. Reject a stale
        # scorer even if the caller has supplied a valid old package and cache.
        for name in sorted(names):
            if (
                name.startswith("experiments/asr/")
                and name.endswith(".py")
                and Path(name).name != "__init__.py"
                and archive.read(name) != (HERE / Path(name).name).read_bytes()
            ):
                raise ValueError(f"Different decoder source in package: {name}")
    use_both = lang == "zh" and not single and not sessions
    if blend and not use_both:
        raise ValueError("--blend is incompatible with the packaged listening mode")
    release = {"package_sha256": key, "package_bytes": small_run.sizes(app).total()}
    if sealed:
        from . import small_assets

        fingerprint, sizes = small_assets.verify(base.parent, key)
        release.update(cache_sha256=fingerprint, cache_bytes=sizes.total())
    return use_both, release


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("lang", choices=PRIMARY)
    p.add_argument("--base", type=Path, required=True, help="Restored kaldi directory")
    p.add_argument(
        "--package", type=Path, help="Match the prepared zipapp and record its digest and size"
    )
    p.add_argument("--split", choices=SPLITS, default="confirm")
    p.add_argument("--blend", action="store_true", help="Use both Mandarin acoustic models")
    p.add_argument("--sessions", action="store_true", help="Offline batch adaptation per speaker")
    p.add_argument(
        "--per-wav",
        action="store_true",
        help="Extract MFCC and optional Mandarin pitch separately for each WAV",
    )
    p.add_argument("--first-pass", type=Path, help="Reuse verified isolated SI lattices only")
    p.add_argument(
        "--feature-cache",
        type=Path,
        help="Reuse the checked per-wav directory of a previous run across different models",
    )
    p.add_argument("--nj", type=int, default=8)
    p.add_argument("--work", type=Path, help="Keep the new decoder workspace for inspection")
    p.add_argument("--stage", choices=("decode", "score", "both"), default="both")
    p.add_argument("--output", type=Path)
    p.add_argument(
        "--histogram", type=Path, help="Official clip counts by sample, length and edit distance"
    )
    args = p.parse_args()
    if args.stage != "both" and args.work is None:
        p.error("--work is required for separate stages")
    if args.stage != "decode" and args.output is None:
        p.error("--output is required when scoring")
    if args.histogram is not None and (
        args.stage == "decode"
        or args.split != "official"
        or args.histogram.resolve() == args.output.resolve()
    ):
        p.error("--histogram needs a separate file for official scoring")
    release = {}
    if args.package is not None:
        if any(p and p.resolve() == args.package.resolve() for p in (args.output, args.histogram)):
            p.error("Use separate files for the package and scores")
        args.blend, release = _release(
            args.package, args.base, args.lang, args.sessions, args.blend
        )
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
            first_pass=args.first_pass,
            per_wav=args.per_wav,
            feature_cache=args.feature_cache,
        )
        if hyps is None:
            print(f"Recorded {args.lang} {args.split} decode in {work}")
            return
        if release:
            _, current = _release(args.package, args.base, args.lang, args.sessions, args.blend)
            if current != release:
                raise ValueError("The evaluated package or cache was replaced during recognition")
        histogram = Counter() if args.histogram is not None else None
        rows = score(args.lang, args.split, hyps, histogram=histogram)
        if args.sessions:
            for row in rows:
                row["protocol"] = "offline-speaker"
        if args.per_wav:
            for row in rows:
                row["features"] = "per-wav"
        for row in rows:
            row.update(release)
        if histogram is not None:
            counts, exact, mean = _distribution(histogram, args.lang, args.sessions)
            if args.per_wav:
                for row in counts:
                    row["features"] = "per-wav"
            for row in counts:
                row.update(release)
            _write_csv(args.histogram, counts)
            print(f"Exact transcripts {exact}/{len(hyps)}, unweighted mean error rate {mean:.4%}")
        _write_csv(args.output, rows)

    n, new = (sum(r[k] for r in rows) for k in ("reference", "final"))
    metric = "WER" if args.lang == "en" else "CER"
    if args.split == "validation":
        print(f"{args.lang} validation {len(hyps)} clips {metric} {new}/{n} ({new / n:.2%})")
        return
    old = sum(r["full"] for r in rows)
    print(
        f"{args.lang} {args.split} {len(hyps)} clips {metric} "
        f"full {old}/{n} ({old / n:.2%}), small {new}/{n} ({new / n:.2%}), "
        f"delta {(new - old) * 100 / n:+.2f} pp"
    )


if __name__ == "__main__":
    main()
