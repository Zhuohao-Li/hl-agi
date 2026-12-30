"""Train a compact English boosted-MMI GMM from the deep SAT training workspace."""

import argparse
import gzip
import shutil
import subprocess
from pathlib import Path

from . import kaldi_setup, small_acoustic

SCRIPT = Path(__file__).with_name("kaldi_mmi.sh")
GRAPH = "variants/en/deep/expand/exp/sat"
TRAIN = "deep/en"


def _check_alignments(source, tools):
    """Refuse a partial training set or any speaker split with stale alignments."""
    data, sat = source / "data/train", source / "exp/sat"
    nj = int((sat / "num_jobs").read_text())
    if nj <= 0:
        raise ValueError("Missing SAT jobs")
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
        if not (sat / f"trans.{j}").stat().st_size:
            raise ValueError("Missing speaker transforms")
        lengths = subprocess.check_output(
            [tools / "feat-to-len", f"scp:{subset}/feats.scp", "ark,t:-"]
        )
        actual = [(sid, int(n)) for sid, n in (line.split() for line in lengths.splitlines())]
        with gzip.open(sat / f"ali.{j}.gz") as archive:
            alignments = subprocess.check_output(
                [tools / "copy-int-vector", "ark:-", "ark,t:-"], input=archive.read()
            )
        aligned = [(row[0], len(row) - 1) for row in (l.split() for l in alignments.splitlines())]
        if not actual or actual != aligned or any(n <= 0 for _, n in actual):
            raise ValueError(f"Alignment mismatch in SAT shard {j}")
        for sid, n in actual:
            if sid in frames:
                raise ValueError("Repeated training utterance")
            frames[sid] = n
    for name in ("text", "feats.scp", "utt2spk"):
        ids = [row.split()[0] for row in (data / name).read_bytes().splitlines()]
        if len(ids) != len(frames) or set(ids) != frames.keys():
            raise ValueError(f"Incomplete training partition for {name}")
    return nj, len(frames), sum(frames.values())


def prepare(base, work):
    """Use only existing train alignments. Keep all recipe writes private."""
    source = base / TRAIN
    sat, graph = source / "exp/sat", base / GRAPH
    stamp = (source / "train.sha256").read_bytes()
    if not stamp.strip() or any((p / ".complete").read_bytes() != stamp for p in (sat, graph)):
        raise ValueError("Inconsistent training manifest")
    for name in ("tree", "final.mat", "final.mdl", "final.alimdl"):
        if (sat / name).read_bytes() != (graph / name).read_bytes():
            raise ValueError(f"Expanded graph disagrees with trained SAT model: {name}")
    nj, clips, frames = _check_alignments(source, base / "env/bin")
    print(f"Verified {clips} train utterances, {frames} frames in {nj} jobs", flush=True)

    work.mkdir(parents=True)
    kaldi_setup.configure(work, "en", base / "source", base / "env/bin")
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


def recipe(text):
    """Limit denominator search expense for the 100 h fit, keeping all EBW updates."""
    old = "--beam 10 --lattice-beam 5 --max-active 2500"
    if text.count(old) != 1:
        raise ValueError("Unexpected MMI recipe")
    return text.replace(old, "--beam 8 --lattice-beam 4 --max-active 1250")


def fit(base, work, jobs):
    if not 1 <= jobs <= 9:
        raise ValueError("Use 1–9 parallel jobs")
    prepare(base, work)
    subprocess.run(
        ["bash", "-c", recipe(SCRIPT.read_text()), SCRIPT, str(jobs)], cwd=work, check=True
    )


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


def export(base, work):
    """Convert the completed text model to one compatible SAT model, no extra decoder."""
    from tempfile import TemporaryDirectory

    sat, mmi = work / "exp/sat", work / "exp/mmi"
    _check_origin(sat, mmi)
    if not (sat / ".complete").read_bytes().strip():
        raise ValueError("Missing SAT training stamp")
    if (work / "export").exists() or (work / "en.sat").exists():
        raise FileExistsError("Existing MMI export")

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
        binary = root / "converted.mdl"
        subprocess.run(
            [base / "env/bin/gmm-copy", "--binary=true", mmi / "final.mdl", binary], check=True
        )
        boosted = _preserve_header((sat / "final.mdl").read_bytes(), binary.read_bytes())
        (target / "final.mdl").write_bytes(boosted)
        payload = small_acoustic.pack(target)
        (root / "en.sat").write_bytes(payload)
        (root / "export").rename(work / "export")
        (root / "en.sat").rename(work / "en.sat")
    return payload


def packed(work, original_sat):
    """Require the compact replacement to retain the original graph and SI model."""
    target = work / "export/exp/sat"
    _check_origin(original_sat, target)
    if (original_sat / "final.alimdl").read_bytes() != (target / "final.alimdl").read_bytes():
        raise ValueError("Changed alignment model")
    payload = small_acoustic.pack(target)
    if payload != (work / "en.sat").read_bytes():
        raise ValueError("Inconsistent MMI export")
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path, help="Fresh training directory, e.g. runs/hl-mmi/en")
    parser.add_argument("--jobs", type=int, default=9, help="Maximum parallel recipe jobs")
    parser.add_argument("--export-only", action="store_true", help="Use a completed training run")
    args = parser.parse_args()
    work = args.work.resolve()
    if not args.export_only:
        fit(kaldi_setup.BASE, work, args.jobs)
    data = export(kaldi_setup.BASE, work)
    print(work / "en.sat", len(data), "bytes")


if __name__ == "__main__":
    main()
