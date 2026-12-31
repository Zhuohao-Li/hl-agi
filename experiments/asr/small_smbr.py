"""One state-level minimum Bayes risk pass on a completed English bMMI run.

python -m experiments.asr.small_smbr runs/hl-mmi/en runs/hl-smbr/en --jobs 4
Add --refresh-denominator to generate new competing paths using the fourth bMMI update.
"""

import argparse
import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.asr import kaldi_setup, small_mmi
from experiments.asr import small_mmi_audit as checks


def recipe(text):
    """Make the pinned recipe apply both model and mixture-weight smoothing."""
    # Upstream sets smooth_to_mode, checks smooth_to_model and never passes weight_tau.
    for old, new in (
        ("smooth_to_mode=true", "smooth_to_model=true"),
        ("gmm-est-weights-ebw - ", "gmm-est-weights-ebw --weight-tau=$weight_tau - "),
    ):
        if text.count(old) != 1:
            raise ValueError("Unexpected upstream sMBR recipe")
        text = text.replace(old, new)
    return text


def prepare(base, source, work, *, refresh_jobs=None):
    """Reuse the training streams and optionally refresh the lattices in a new workspace."""
    source, work = source.resolve(strict=True), work.resolve()
    if work.is_relative_to(source):
        raise ValueError("Use a fresh sMBR workspace outside the bMMI run")
    sat, mmi = source / "exp/sat", source / "exp/mmi"
    small_mmi._check_train(source, "en")
    previous = checks.audit(source, updates=4)
    nj = previous["jobs"]
    if nj != int((sat / "num_jobs").read_text()):
        raise ValueError("Inconsistent SAT job count")
    stamp = (source / "train.sha256").read_bytes()
    if not stamp.strip() or stamp != (sat / ".complete").read_bytes():
        raise ValueError("Changed SAT training manifest")
    small_mmi._check_origin(sat, mmi)
    small_mmi.packed(source, sat, raw_base=base)
    work.mkdir(parents=True)
    kaldi_setup.configure(work, "en", base / "source", base / "env/bin")
    dest = work / "exp/sat"
    shutil.copytree(source / "export/exp/sat", dest)
    for name in ("phones.txt", "num_jobs"):
        shutil.copyfile(sat / name, dest / name)
    for j in range(1, nj + 1):
        for name in (f"ali.{j}.gz", f"trans.{j}"):
            if not (sat / name).stat().st_size:
                raise ValueError(f"Empty SAT input {name}")
            shutil.copyfile(sat / name, dest / name)
        if not (mmi / f"den/lat.{j}.gz").stat().st_size:
            raise ValueError(f"Empty denominator lattice {j}")
    for name in ("train", "lang"):
        shutil.copytree(mmi / name, work / name)
    # Preserve the training speaker-to-transform mapping when jobs is below nj.
    (work / f"train/split{nj}").touch()
    if refresh_jobs is not None:
        return _refresh(base, source, work, refresh_jobs, previous)
    (work / "den").symlink_to(mmi / "den", target_is_directory=True)
    return previous


def _refresh_inputs(base, source, work, nj):
    """Tie the new search to the unquantized fourth update and the exact SAT inputs."""
    from . import kaldi_clean_fit, kaldi_rank_sample

    train = source / "data/train"
    sat, mmi = source / "exp/sat", source / "exp/mmi"
    expected = {
        kaldi_rank_sample.TRAIN100: "4e671c34a2a2acae343467a918b5c290a062f9d1c5a2cb3ca5bea05908c6fa55",
        kaldi_clean_fit.COMBINED: kaldi_clean_fit.TRAIN_TEXT,
    }
    stamp = (sat / ".complete").read_text().strip()
    if hashlib.sha256((train / "text").read_bytes()).hexdigest() != expected.get(stamp):
        raise ValueError("Unrecognized English training partition")
    for folder in [".", *(f"split{nj}/{j}" for j in range(1, nj + 1))]:
        for name in ("text", "feats.scp", "cmvn.scp", "utt2spk", "spk2utt"):
            if (train / folder / name).read_bytes() != (
                work / "train" / folder / name
            ).read_bytes():
                raise ValueError(f"Changed bMMI training input {folder}/{name}")
    with TemporaryDirectory(dir=work) as tmp:
        model = small_mmi._binary(base, sat, mmi, Path(tmp) / "model.mdl")
    if model != (work / "exp/sat/final.mdl").read_bytes():
        raise ValueError("Expected full-precision bMMI4 model")
    shards, lengths = small_mmi._alignment_frames(source, base / "env/bin")
    if shards != nj:
        raise ValueError("Changed training shard count")
    return {key.decode(): n for key, n in lengths.items()}


def _refreshed_counts(den, train, previous, lengths):
    """A wider search may recover prior failures but must not lose any training path."""
    nj = previous["jobs"]
    if int((den / "num_jobs").read_text()) != nj:
        raise ValueError("Changed denominator job count")
    failed, frames = set(), 0
    remaining = set(lengths)
    for j in range(1, nj + 1):
        keys = checks._keys(train / f"split{nj}/{j}/feats.scp")
        if not keys <= remaining or not (den / f"lat.{j}.gz").stat().st_size:
            raise ValueError(f"Invalid refreshed denominator shard {j}")
        remaining -= keys
        path = den / f"log/decode_den.{j}.log"
        omitted, n = checks._denominator(path, keys)
        text = path.read_text()
        flags = {
            "--beam=10",
            "--lattice-beam=6",
            "--acoustic-scale=0.08",
            "--max-active=2500",
            "exp/sat/final.mdl",
            f"ark:exp/sat/trans.{j}",
            f"scp:train/split{nj}/{j}/feats.scp",
        }
        command = set(text.splitlines()[0].split())
        if not flags <= command or not any(s.endswith("/dengraph/HCLG.fst") for s in command):
            raise ValueError(f"Unexpected denominator search settings in shard {j}")
        rows = re.findall(
            r"Log-like per frame for utterance (\S+) is \S+ over (\d+) frames\.", text
        )
        if any(lengths[key] != int(count) for key, count in rows):
            raise ValueError(f"Changed denominator frame count in shard {j}")
        failed.update(omitted)
        frames += n
    old = set(previous["failed"])
    if remaining or len(lengths) != previous["aligned"] or not failed <= old <= lengths.keys():
        raise ValueError("Refreshed search lost training coverage")
    recovered = sorted(old - failed)
    if frames != previous["frames"] + sum(lengths[k] for k in recovered):
        raise ValueError("Unexpected denominator frame change")
    counts = {
        "jobs": nj,
        "aligned": len(lengths),
        "used": len(lengths) - len(failed),
        "frames": frames,
        "failed": sorted(failed),
    }
    return counts, recovered


def _refresh(base, source, work, jobs, previous):
    """Preserve the training unigram graph while widening only its acoustic search."""
    nj = previous["jobs"]
    lengths = _refresh_inputs(base, source, work, nj)
    old, den = source / "exp/mmi/den", work / "den"
    # make_denlats.sh reuses a newer HCLG. Copy it after the model, without preserving mtime.
    graph = "dengraph/HCLG.fst"
    if not (old / graph).stat().st_size:
        raise ValueError("Empty bMMI training graph")
    (den / "dengraph").mkdir(parents=True)
    shutil.copyfile(old / graph, den / graph)
    search = ["--beam", "10", "--lattice-beam", "6", "--max-active", "2500", "--acwt", "0.08"]
    subprocess.run(
        [
            "steps/make_denlats.sh",
            "--cmd",
            f"run.pl --max-jobs-run {jobs}",
            "--nj",
            str(nj),
            "--num-threads",
            "1",
            "--transform-dir",
            "exp/sat",
            *search,
            "train",
            "lang",
            "exp/sat",
            "den",
        ],
        cwd=work,
        check=True,
    )
    for name in (graph, "lang/G.fst", "lang/words.txt", "lang/phones.txt"):
        if (den / name).read_bytes() != (old / name).read_bytes():
            raise ValueError(f"Changed denominator graph input {name}")
    counts, recovered = _refreshed_counts(den, work / "train", previous, lengths)
    report = {
        "before": previous,
        "after": counts,
        "recovered": {key: lengths[key] for key in recovered},
        "text_sha256": hashlib.sha256((work / "train/text").read_bytes()).hexdigest(),
        "model_sha256": hashlib.sha256((work / "exp/sat/final.mdl").read_bytes()).hexdigest(),
        "graph_sha256": hashlib.sha256((den / graph).read_bytes()).hexdigest(),
    }
    (den / "coverage.json").write_text(json.dumps(report, indent=2) + "\n")
    print("Recovered training paths", report["recovered"], flush=True)
    return counts


def _accumulator(path, used, failed, frames):
    text = checks._log(path)
    flags = text.splitlines()[0].split()
    if "--acoustic-scale=0.08" not in flags or "--one-silence-class=true" not in flags:
        raise ValueError(f"Unexpected sMBR settings in {path}")
    checks._expect(
        text, path, r"Done (\d+) lattices with errors on (\d+), #frames is (\d+)", used, 0, frames
    )
    checks._expect(text, path, r"Done (\d+) files, (\d+) had errors\.", used, failed)
    if re.findall(r"lattice-to-smbr-post.*Done (\d+) lattices\.", text) != [str(used)]:
        raise ValueError(f"Incomplete sMBR posterior counts in {path}")


def audit(work):
    """Require one completed update and the matching training coverage in every shard."""
    train, den, out = work / "train", work / "den", work / "exp/smbr"
    nj = int((out / "num_jobs").read_text())
    if nj < 1 or any(int((p / "num_jobs").read_text()) != nj for p in (work / "exp/sat", den)):
        raise ValueError("Inconsistent sMBR job count")
    remaining = checks._keys(train / "feats.scp")
    if remaining != checks._keys(train / "text"):
        raise ValueError("Inconsistent sMBR training keys")
    aligned, failed, frames = len(remaining), [], 0
    for j in range(1, nj + 1):
        shard = checks._keys(train / f"split{nj}/{j}/feats.scp")
        if not shard <= remaining:
            raise ValueError(f"Repeated or foreign sMBR training keys in shard {j}")
        remaining -= shard
        omitted, n = checks._denominator(den / f"log/decode_den.{j}.log", shard)
        _accumulator(out / f"log/acc.0.{j}.log", len(shard) - len(omitted), len(omitted), n)
        failed.extend(omitted)
        frames += n
    if remaining:
        raise ValueError("Incomplete training partition")
    if len(list((out / "log").glob("update.*.log"))) != 1 or not (out / "final.mdl").samefile(
        out / "1.mdl"
    ):
        raise ValueError("Expected exactly one sMBR update")
    text = checks._log(out / "log/update.0.log")
    flags = {"--smooth-from-model=true", "--tau=1600", "--weight-tau=160"}
    if not flags <= set(text.splitlines()[0].split()) or re.findall(
        r"Written model to exp/smbr/(\d+)\.mdl", text
    ) != ["1"]:
        raise ValueError("Unexpected sMBR update settings")
    return {
        "jobs": nj,
        "aligned": aligned,
        "used": aligned - len(failed),
        "frames": frames,
        "failed": sorted(failed),
        "updates": 1,
    }


def fit(base, source, work, jobs, *, refresh_denominator=False):
    if type(jobs) is not int or jobs < 1:
        raise ValueError("Expected positive parallel job count")
    previous = prepare(base, source, work, refresh_jobs=jobs if refresh_denominator else None)
    text = recipe((work / "steps/train_smbr.sh").read_text())
    (work / "train_smbr.sh").write_text(text)
    subprocess.run(
        [
            "bash",
            "train_smbr.sh",
            "--cmd",
            f"run.pl --max-jobs-run {jobs}",
            "--num-iters",
            "1",
            "--tau",
            "1600",
            "--weight-tau",
            "160",
            "--acwt",
            "0.08",
            "--one-silence-class",
            "true",
            "train",
            "lang",
            "exp/sat",
            "den",
            "exp/smbr",
        ],
        cwd=work,
        check=True,
    )
    counts = audit(work)
    if counts != {**previous, "updates": 1}:
        raise ValueError("sMBR and denominator training coverage differ")
    print("sMBR training coverage", counts, flush=True)
    shutil.copyfile(work / "exp/sat/.complete", work / "exp/smbr/.complete")
    # Make the standard SAT exporter read this run's single sMBR model.
    (work / "exp/mmi").symlink_to("smbr", target_is_directory=True)
    return small_mmi.export(base, work)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Completed four-pass English bMMI directory")
    parser.add_argument("work", type=Path, help="New sMBR training directory")
    parser.add_argument("--jobs", type=int, default=4, help="Maximum concurrent training jobs")
    parser.add_argument(
        "--refresh-denominator",
        action="store_true",
        help="Re-decode the training unigram graph with the full-precision bMMI4 GMM",
    )
    args = parser.parse_args()
    data = fit(
        kaldi_setup.BASE,
        args.source,
        args.work,
        args.jobs,
        refresh_denominator=args.refresh_denominator,
    )
    print(args.work / "en.sat", len(data), "bytes")


if __name__ == "__main__":
    main()
