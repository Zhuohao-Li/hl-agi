"""Train a compact boosted-MMI GMM from English deep/clean-460 or Mandarin context SAT."""

import argparse
import gzip
import hashlib
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from . import kaldi_audit, kaldi_gate, kaldi_setup, small_acoustic, small_mmi_audit

SCRIPT = Path(__file__).with_name("kaldi_mmi.sh")
GRAPH = "variants/en/deep/expand/exp/sat"
TRAIN = "deep/en"
# The final context SAT alignment pass (iteration 13) rejected these two train clips.
# Only these exact key/length pairs may be absent. A new fit needs a new audit.
ZH_MISSING = {b"S0022-017475": 452, b"S0247-089137": 353}
ZH_TEXT = "6dff6f8418eef370aed56cca830359e2454b6a3657345248ed0ca5cac796d07d"
ZH_ALIGNED = "64a0cd3e85b04b41fcd3b276b18da562966888fa9bfb7c31abcd89a9642d76ee"


def _check_splits(data, sat, nj, tools):
    """Verify the speaker, waveform features and transcript on every SAT shard."""
    tables = ("utt2spk", "spk2utt", "feats.scp", "cmvn.scp", "text")
    remaining = {k: kaldi_audit._table(data / k) for k in tables}
    for j in range(1, nj + 1):
        subset = data / f"split{nj}/{j}"
        rows = {k: kaldi_audit._table(subset / k) for k in tables}
        utt, spk = rows["utt2spk"], rows["spk2utt"]
        inverse = [(u, s) for s, ids in spk.items() for u in ids.split()]
        if (
            not utt
            or len(inverse) != len(utt)
            or dict(inverse) != utt
            or spk.keys() != rows["cmvn.scp"].keys()
            or not utt.keys() == rows["feats.scp"].keys() == rows["text"].keys()
        ):
            raise ValueError(f"Inconsistent speaker or feature assignments in SAT shard {j}")
        for name in tables:
            for key, value in rows[name].items():
                if remaining[name].pop(key, None) != value:
                    raise ValueError(f"Changed or repeated {name} entry in SAT shard {j}")
        archive = sat / f"trans.{j}"
        if not archive.stat().st_size:
            raise ValueError("Missing speaker transforms")
        text = subprocess.check_output([tools / "copy-matrix", f"ark:{archive}", "ark,t:-"])
        if kaldi_gate._adapted(text.decode()).keys() != spk.keys():
            raise ValueError(f"Mismatched speaker transforms in SAT shard {j}")
    if any(remaining.values()):
        raise ValueError("Incomplete SAT training shards")


def _alignment_frames(source, tools, *, missing=None):
    """Check every train key, including the lengths of any known SAT omissions."""
    missing = missing or {}
    data, sat = source / "data/train", source / "exp/sat"
    nj = int((sat / "num_jobs").read_text())
    if nj <= 0:
        raise ValueError("Missing SAT jobs")
    _check_splits(data, sat, nj, tools)
    frames = {}
    for j in range(1, nj + 1):
        subset = data / f"split{nj}/{j}"
        for key in ("feats.scp", "cmvn.scp"):
            for row in (subset / key).read_text().splitlines():
                path, offset = row.split(maxsplit=1)[1].rsplit(":", 1)
                if (
                    not Path(path).is_absolute()
                    or not offset.isdecimal()
                    or not Path(path).is_file()
                ):
                    raise ValueError("Expected local training feature archives")
        lengths = subprocess.check_output(
            [tools / "feat-to-len", f"scp:{subset}/feats.scp", "ark,t:-"]
        )
        actual = [(sid, int(n)) for sid, n in (line.split() for line in lengths.splitlines())]
        with gzip.open(sat / f"ali.{j}.gz") as archive:
            alignments = subprocess.check_output(
                [tools / "copy-int-vector", "ark:-", "ark,t:-"], input=archive.read()
            )
        aligned = [(row[0], len(row) - 1) for row in (l.split() for l in alignments.splitlines())]
        expected = [(k, n) for k, n in actual if k not in missing]
        if not expected or expected != aligned or any(n <= 0 for _, n in actual):
            raise ValueError(f"Alignment mismatch in SAT shard {j}")
        for sid, n in actual:
            if sid in frames:
                raise ValueError("Repeated training utterance")
            frames[sid] = n
    for name in ("text", "feats.scp", "utt2spk"):
        ids = [row.split()[0] for row in (data / name).read_bytes().splitlines()]
        if len(ids) != len(frames) or set(ids) != frames.keys():
            raise ValueError(f"Incomplete training partition for {name}")
    for key, length in missing.items():
        if frames.pop(key, None) != length:
            raise ValueError("Changed or absent SAT exclusion")
    return nj, frames


def _check_alignments(source, tools, *, missing=None):
    nj, frames = _alignment_frames(source, tools, missing=missing)
    return nj, len(frames), sum(frames.values())


def _filter_train(data, nj, missing):
    """Preserve SAT speaker partitions and remove only audited unaligned rows."""
    for folder in (data, *(data / f"split{nj}/{j}" for j in range(1, nj + 1))):
        for name in ("text", "feats.scp", "utt2dur", "utt2spk", "wav.scp"):
            path = folder / name
            lines = path.read_bytes().splitlines(keepends=True)
            path.write_bytes(b"".join(row for row in lines if row.split()[0] not in missing))
        path = folder / "spk2utt"
        rows = []
        for row in path.read_bytes().splitlines():
            speaker, *ids = row.split()
            kept = [sid for sid in ids if sid not in missing]
            if not kept:
                raise ValueError("SAT exclusion removed an entire speaker")
            rows.append(b" ".join([speaker, *kept]) + b"\n")
        path.write_bytes(b"".join(rows))
    # Kaldi regenerates older splits and would risk changing speaker-to-job mapping.
    (data / f"split{nj}").touch()
    digest = hashlib.sha256((data / "text").read_bytes()).hexdigest()
    (data / "text.sha256").write_text(digest + "\n")
    print(f"Filtered training text SHA-256 {digest}", flush=True)
    return digest


def _training_roots(base, lang, clean460):
    if lang not in ("en", "zh"):
        raise ValueError("Expected en or zh")
    if clean460:
        if lang != "en":
            raise ValueError("--clean460 requires English")
        from . import kaldi_clean_fit

        source = base / kaldi_clean_fit.WORK
        sat = kaldi_clean_fit.completed_sat(base)
        kaldi_clean_fit.transcripts(source)
        return source, sat, sat
    source = base / (TRAIN if lang == "en" else "context/zh")
    sat = source / "exp/sat"
    graph = base / GRAPH if lang == "en" else sat
    return source, sat, graph


def prepare(base, work, lang="en", *, clean460=False):
    """Use only existing train alignments. Keep all recipe writes private."""
    source, sat, graph = _training_roots(base, lang, clean460)
    stamp = (source / "train.sha256").read_bytes()
    if not stamp.strip() or any((p / ".complete").read_bytes() != stamp for p in (sat, graph)):
        raise ValueError("Inconsistent training manifest")
    hclg = graph / "graph_direct/HCLG.fst"
    if not hclg.is_file() or not hclg.stat().st_size:
        raise ValueError("Build a complete direct decoding graph before starting MMI")
    if lang == "en" and sat != graph:
        for name in ("tree", "final.mat", "final.mdl", "final.alimdl"):
            if (sat / name).read_bytes() != (graph / name).read_bytes():
                raise ValueError(f"Expanded graph disagrees with trained SAT model: {name}")
    if (
        lang == "zh"
        and hashlib.sha256((source / "data/train/text").read_bytes()).hexdigest() != ZH_TEXT
    ):
        raise ValueError("Changed AISHELL training partition")
    missing = ZH_MISSING if lang == "zh" else {}
    nj, clips, frames = _check_alignments(source, base / "env/bin", missing=missing)
    print(f"Verified {clips} train utterances, {frames} frames in {nj} jobs", flush=True)

    work.mkdir(parents=True)
    kaldi_setup.configure(work, lang, base / "source", base / "env/bin")
    dest = work / "exp/sat"
    dest.mkdir(parents=True)
    shutil.copyfile(source / "train.sha256", work / "train.sha256")
    for name in (
        ".complete",
        "num_jobs",
        "tree",
        "phones.txt",
        "final.mat",
        "final.mdl",
        "final.alimdl",
        "splice_opts",
        "cmvn_opts",
        *(f"ali.{j}.gz" for j in range(1, nj + 1)),
        *(f"trans.{j}" for j in range(1, nj + 1)),
    ):
        shutil.copyfile(sat / name, dest / name)
    (dest / "graph_direct").symlink_to((graph / "graph_direct").resolve(strict=True))
    for folder in ("data/train", "data/lang"):
        shutil.copytree(source / folder, work / folder)
    if missing and _filter_train(work / "data/train", nj, missing) != ZH_ALIGNED:
        raise ValueError("Mismatched filtered training partition")


def recipe(text, lang="en", *, updates=4):
    """Keep denominator search fixed across successive blocks of four EBW updates."""
    old = "--beam 10 --lattice-beam 5 --max-active 2500"
    steps = "--boost 0.05 --num-iters 4"
    small_mmi_audit.check_updates(updates)
    if text.count(old) != 1 or text.count(steps) != 1:
        raise ValueError("Unexpected MMI recipe")
    opts = (
        "--beam 7 --lattice-beam 3 --max-active 950"
        if lang == "zh"
        else "--beam 8 --lattice-beam 4 --max-active 1250"
    )
    return text.replace(old, opts).replace(steps, f"--boost 0.05 --num-iters {updates}")


def fit(base, work, jobs, lang="en", *, updates=4, clean460=False):
    if type(jobs) is not int or jobs < 1:
        raise ValueError("Expected positive parallel job count")
    script = recipe(SCRIPT.read_text(), lang, updates=updates)
    prepare(base, work, lang, clean460=clean460)
    subprocess.run(["bash", "-c", script, SCRIPT, str(jobs)], cwd=work, check=True)


def _preserve_header(original, model):
    """The text round-trip rounds SAT transition costs, which are not EBW parameters."""
    header, counts, _, _ = small_acoustic._read(original)
    new_header, updated_counts, _, _ = small_acoustic._read(model)
    marker = b"</TransitionModel> "
    if (
        marker not in header
        or marker not in new_header
        or new_header.split(marker, 1)[1] != header.split(marker, 1)[1]
        or counts != updated_counts
    ):
        raise ValueError("MMI changed Gaussian correspondences")
    return header + model[len(new_header) :]


def _check_origin(sat, other):
    for name in (".complete", "tree", "final.mat", "splice_opts", "cmvn_opts"):
        if (sat / name).read_bytes() != (other / name).read_bytes():
            raise ValueError(f"SAT and MMI disagree on {name}")


def _payload(lang):
    if lang not in ("en", "zh"):
        raise ValueError("Expected en or zh")
    return f"{lang}.sat"


def _check_train(work, lang):
    # train.sha256 remains the SAT lineage. The filtered text is a separate
    # manifest for the subset used for both denominator search and EBW.
    stamp = work / "data/train/text.sha256"
    if lang == "zh":
        if stamp.read_text().strip() != ZH_ALIGNED or any(
            hashlib.sha256((work / folder / "text").read_bytes()).hexdigest() != ZH_ALIGNED
            for folder in ("data/train", "exp/mmi/train")
        ):
            raise ValueError("Changed MMI training partition")
    elif stamp.exists():
        raise ValueError("Mandarin MMI workspace requires --lang zh")
    elif lang == "en":
        from . import kaldi_clean_fit

        if (work / "exp/sat/.complete").read_text().strip() == kaldi_clean_fit.COMBINED:
            # sMBR copies the verified denominator partition to its own train directory.
            paths = (
                ("train",) if (work / "exp/mmi").is_symlink() else ("data/train", "exp/mmi/train")
            )
            for path in paths:
                if (
                    hashlib.sha256((work / path / "text").read_bytes()).hexdigest()
                    != kaldi_clean_fit.TRAIN_TEXT
                ):
                    raise ValueError("Changed clean-460 MMI training partition")


def _binary(base, sat, mmi, dest):
    subprocess.run(
        [base / "env/bin/gmm-copy", "--binary=true", mmi / "final.mdl", dest], check=True
    )
    return _preserve_header((sat / "final.mdl").read_bytes(), dest.read_bytes())


def export(base, work, lang="en"):
    """Convert the completed text model to one compatible SAT model, no extra decoder."""
    sat, mmi = work / "exp/sat", work / "exp/mmi"
    _check_origin(sat, mmi)
    if not (sat / ".complete").read_bytes().strip():
        raise ValueError("Missing SAT training stamp")
    asset = _payload(lang)
    if (work / "export").exists() or (work / asset).exists():
        raise FileExistsError("Existing MMI export")
    _check_train(work, lang)

    def transitions(path):
        return subprocess.check_output(
            [base / "env/bin/copy-transition-model", "--binary=false", path, "-"]
        )

    if transitions(sat / "final.mdl") != transitions(mmi / "final.mdl"):
        raise ValueError("MMI changed SAT transitions")
    with TemporaryDirectory(dir=work) as tmp:
        root = Path(tmp)
        target = root / "export/exp/sat"
        target.mkdir(parents=True)
        for name in (".complete", "tree", "final.mat", "splice_opts", "cmvn_opts", "final.alimdl"):
            shutil.copyfile(sat / name, target / name)
        boosted = _binary(base, sat, mmi, root / "converted.mdl")
        (target / "final.mdl").write_bytes(boosted)
        (root / "export/model.sha256").write_text(hashlib.sha256(boosted).hexdigest() + "\n")
        payload = small_acoustic.pack(target)
        (root / asset).write_bytes(payload)
        (root / "export").rename(work / "export")
        (root / asset).rename(work / asset)
    return payload


def packed(work, original_sat, lang="en", *, raw_base=None):
    """Require the compact replacement to retain the original graph and SI model."""
    target = work / "export/exp/sat"
    _check_origin(original_sat, target)
    if (original_sat / "final.alimdl").read_bytes() != (target / "final.alimdl").read_bytes():
        raise ValueError("Changed alignment model")
    # Two different float models can produce the exact same SAT1 bytes.
    # sMBR and SAT2 consume those original floats. For exports predating
    # the digest, regenerate the binary from the discriminative fit.
    stamp = work / "export/model.sha256"
    if stamp.exists() or raw_base is not None:
        if stamp.exists():
            expected = stamp.read_text().strip()
        else:
            with TemporaryDirectory() as tmp:
                raw = _binary(raw_base, original_sat, work / "exp/mmi", Path(tmp) / "converted.mdl")
                expected = hashlib.sha256(raw).hexdigest()
        if hashlib.sha256((target / "final.mdl").read_bytes()).hexdigest() != expected:
            raise ValueError("Changed full-precision MMI export")
    payload = small_acoustic.pack(target)
    if payload != (work / _payload(lang)).read_bytes():
        raise ValueError("Inconsistent MMI export")
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path, help="Fresh training directory, e.g. runs/hl-mmi/en")
    parser.add_argument("--lang", choices=("en", "zh"), default="en")
    parser.add_argument("--clean460", action="store_true", help="Reuse clean-460 SAT alignments")
    parser.add_argument("--jobs", type=int, default=9, help="Maximum parallel recipe jobs")
    parser.add_argument("--updates", type=int, choices=small_mmi_audit.UPDATE_COUNTS, default=4)
    parser.add_argument("--export-only", action="store_true", help="Use a completed training run")
    args = parser.parse_args()
    work = args.work.resolve()
    if not args.export_only:
        fit(
            kaldi_setup.BASE,
            work,
            args.jobs,
            args.lang,
            updates=args.updates,
            clean460=args.clean460,
        )
    elif args.clean460:
        _, sat, _ = _training_roots(kaldi_setup.BASE, args.lang, True)
        _check_origin(sat, work / "exp/sat")
    counts = small_mmi_audit.audit(work, updates=args.updates)
    print("MMI training coverage", counts, flush=True)
    data = export(kaldi_setup.BASE, work, args.lang)
    print(work / f"{args.lang}.sat", len(data), "bytes")


if __name__ == "__main__":
    main()
