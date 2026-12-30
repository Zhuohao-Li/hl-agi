"""One state-level minimum Bayes risk pass on a completed English bMMI run.

python -m experiments.asr.small_smbr runs/hl-mmi/en runs/hl-smbr/en --jobs 4
"""

import argparse
import re
import shutil
import subprocess
from pathlib import Path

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


def prepare(base, source, work):
    """Reuse the exact training streams and denominator lattices, writing only to work."""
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
    small_mmi.packed(source, sat)  # Check SAT lineage, SI model and packed bMMI export.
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
    (work / "den").symlink_to(mmi / "den", target_is_directory=True)
    return previous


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


def fit(base, source, work, jobs):
    if type(jobs) is not int or jobs < 1:
        raise ValueError("Expected positive parallel job count")
    previous = prepare(base, source, work)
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
        raise ValueError("sMBR and bMMI training coverage differ")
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
    args = parser.parse_args()
    data = fit(kaldi_setup.BASE, args.source, args.work, args.jobs)
    print(args.work / "en.sat", len(data), "bytes")


if __name__ == "__main__":
    main()
