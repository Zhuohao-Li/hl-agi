"""Rebuild triphone trees from an expanded, already aligned Kaldi training set.

    python -m experiments.asr.kaldi_tree en train --nj 2
    python -m experiments.asr.kaldi_tree en graph
    python -m experiments.asr.kaldi_tree zh all --source corpus --name context --sat-only --nj 9

Two-stage training uses 16 LDA and 18 SAT iterations at 60 hours or more.
The source MFCC/CMVN archives must remain in place. Everything that Kaldi
updates, including the graph compiler's language caches, is local to this run.
"""

import argparse
import fcntl
import math
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from . import kaldi_recipe, kaldi_setup

SHORT_SCHEDULE_HOURS = 60
GRAPHS = {
    "en": {"direct": "books", "lm3": "lm3"},
    "zh": {"direct": "dense", "lm3": "lm3", "words": "words"},
}


def sizes(hours):
    """Starting budgets (tree leaves, Gaussian components) for LDA and SAT."""
    if not math.isfinite(hours) or hours <= 0:
        raise ValueError("Expected a positive training duration")
    if hours < 25:
        return (2200, 16000), (2600, 24000)
    if hours < SHORT_SCHEDULE_HOURS:
        return (2600, 24000), (3000, 35000)
    if hours < 120:
        return (3000, 35000), (3500, 50000)
    return (3500, 45000), (4200, 65000)


def _snapshot(source, dest, lang, sat_only):
    """Keep shard numbering and optionally the source LDA and fMLLR transforms."""
    train = dest / "data/train"
    train.mkdir(parents=True)
    for name in ("text", "utt2spk", "spk2utt", "wav.scp", "feats.scp", "cmvn.scp", "utt2dur"):
        shutil.copyfile(source / "data/train" / name, train / name)
    for name in ("feats.scp", "cmvn.scp"):
        with (train / name).open() as stream:
            archives = {Path(row.split()[1].rsplit(":", 1)[0]) for row in stream}
        if not archives or any(not p.is_absolute() or not p.is_file() for p in archives):
            raise ValueError(f"Expected absolute paths to existing training archives in {name}")

    ali = dest / "exp/ali"
    ali.mkdir(parents=True)
    jobs = int((source / "exp/ali/num_jobs").read_text())
    if jobs < 1:
        raise ValueError("Missing alignment jobs")
    shards = [f"ali.{j}.gz" for j in range(1, jobs + 1)]
    if sat_only:
        shards.extend(("final.mat", "splice_opts"))
        shards.extend(f"trans.{j}" for j in range(1, jobs + 1))
        (dest / ".sat-only").touch()
    for item in ("num_jobs", "final.mdl", "phones.txt", "cmvn_opts", *shards):
        file = source / "exp/ali" / item
        if not file.stat().st_size:
            raise ValueError(f"Empty alignment input {file}")
        shutil.copyfile(file, ali / item)

    # mkgraph creates lang_*/tmp. Follow source symlinks and omit cached FSTs.
    names = ["lang"] + [f"lang_{lm}" for lm in GRAPHS[lang].values()]
    if lang == "en":
        names.append("lang_large")  # for lattice rescoring
    for name in names:
        folder = dest / "data" / name
        shutil.copytree(source / "data" / name, folder, ignore=shutil.ignore_patterns("tmp"))
        if (folder / "phones.txt").read_bytes() != (ali / "phones.txt").read_bytes():
            raise ValueError(f"Incompatible phone IDs in {name}")


def workspace(base, lang, source="scale", name="tree", sat_only=False):
    if (
        lang not in GRAPHS
        or source == name
        or not all(re.fullmatch(r"[a-zA-Z0-9_-]+", item) for item in (source, name))
    ):
        raise ValueError("Expected a known language and distinct workspace names")
    base = base.resolve()
    original = base / source / lang
    root = base / name / lang
    if root.resolve() != root.absolute():
        raise ValueError("Refusing a symlinked output workspace")
    stamp = (original / "train.sha256").read_text()
    if not re.fullmatch(r"[0-9a-f]{64}\n?", stamp):
        raise ValueError("Invalid training manifest")
    if root.exists():
        if (root / ".sat-only").is_file() != sat_only:
            raise ValueError("Different training mode. Use a fresh --name")
        if (root / "train.sha256").read_text() != stamp or (root / "source").read_text() != source:
            raise ValueError("Training set changed. Use a fresh --name")
    else:
        root.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=root.parent) as tmp:
            dest = Path(tmp)
            _snapshot(original, dest, lang, sat_only)
            (dest / "train.sha256").write_text(stamp)
            (dest / "source").write_text(source)
            dest.rename(root)
    if not (root / "path.sh").is_file():
        kaldi_setup.configure(root, lang, base / "source", base / "env/bin")
    return root


def train(root, nj=2, lda=None, sat=None):
    with (root / "data/train/utt2dur").open() as durations:
        hours = math.fsum(float(row.split()[1]) for row in durations) / 3600
    default_lda, default_sat = sizes(hours)
    reuse = (root / ".sat-only").is_file()
    if reuse and lda is not None:
        raise ValueError("--lda cannot be used with --sat-only")
    budgets = [sat or default_sat] if reuse else [lda or default_lda, sat or default_sat]
    if nj < 1 or any(not 0 < leaves <= gauss for leaves, gauss in budgets):
        raise ValueError("Expected positive jobs and at least one Gaussian per tree leaf")
    lda_label = "reused" if reuse else budgets[0]
    print(f"{hours:.2f} hours, LDA {lda_label}, SAT {budgets[-1]}, up to {nj} jobs", flush=True)
    script = Path(__file__).resolve().with_suffix(".sh")
    args = [str(nj), *(str(n) for pair in budgets for n in pair)]
    if not reuse and hours >= SHORT_SCHEDULE_HOURS:
        args.insert(0, "--short")
    if reuse and hours >= 400:
        args.insert(0, "--large-sat")
    # Bash may read its script incrementally. Freeze it before a multi-hour run.
    kaldi_recipe.run(root, "bash", "-c", script.read_text(), script, *args)


def graph(root, lang, graphs=None):
    sat = root / "exp/sat"
    stamp = (root / "train.sha256").read_text()
    if not stamp.strip() or (sat / ".complete").read_text() != stamp:
        raise ValueError("SAT training is incomplete")
    for tag in graphs or (("direct",) if lang == "en" else GRAPHS[lang]):
        if tag not in GRAPHS[lang]:
            raise ValueError(f"Unknown graph {tag} for {lang}")
        data = f"data/lang_{GRAPHS[lang][tag]}"
        out = f"exp/sat/graph_{tag}"
        for path in (data, f"{data}/tmp", out):
            if (root / path).resolve() != (root / path).absolute():
                raise ValueError(f"Refusing to write through a symlink in {path}")
        kaldi_recipe.run(root, "utils/mkgraph.sh", data, "exp/sat", out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("lang", choices=GRAPHS)
    p.add_argument("stage", choices=("prepare", "train", "graph", "all"))
    p.add_argument("--base", type=Path, default=kaldi_setup.BASE)
    p.add_argument("--source", default="scale")
    p.add_argument("--name", default="tree")
    p.add_argument("--sat-only", action="store_true", help="Reuse source LDA and fMLLR transforms")
    p.add_argument("--nj", type=int, default=2, help="Maximum simultaneous Kaldi jobs")
    for option in ("--lda", "--sat"):
        p.add_argument(option, type=int, nargs=2, metavar=("LEAVES", "GAUSSIANS"))
    p.add_argument("--graphs", nargs="+", choices=("direct", "lm3", "words"))
    args = p.parse_args()
    base = args.base.resolve()
    # Keep the original lock for existing English runs. Mandarin can train
    # concurrently, but graph compilation has a single shared memory budget.
    training_lock = ".tree.lock" if args.lang == "en" else ".tree-zh.lock"
    with (base / training_lock).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        root = workspace(base, args.lang, args.source, args.name, args.sat_only)
        if args.stage in ("train", "all"):
            train(root, args.nj, args.lda, args.sat)
        if args.stage in ("graph", "all"):
            with (base / ".tree-graph.lock").open("a") as graph_lock:
                fcntl.flock(graph_lock, fcntl.LOCK_EX)
                graph(root, args.lang, args.graphs)


if __name__ == "__main__":
    main()
