"""One unsupervised full fMLLR pass over existing VoxForge GMM lattices.

CMN is per utterance, followed by a transform per speaker within this split.
This is offline adaptation: a speaker's other utterances can affect each result.
Run kaldi_vox first. No references are read or used to estimate the transforms.
"""

import argparse
import re
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from .kaldi_vox import prepare

# The five silence phones in this pinned model have five emitting HMM states
# (show-transitions: phone IDs 1..5). Use the same feature recipe as kaldi_vox.
# Index posteriors by utterance: original lattice shards interleave speakers.
_ADAPT = """
source ./path.sh >&2 || exit 1
set -eo pipefail
model=$1
data=$2
tmp=$3
shift 3
compute-cmvn-stats "scp:$data/feats.scp" "ark:$tmp/stats"
apply-cmvn "ark:$tmp/stats" "scp:$data/feats.scp" ark:- |
    splice-feats --left-context=4 --right-context=4 ark:- ark:- |
    transform-feats "$model/final.mat" ark:- "ark,scp:$tmp/lda,$tmp/lda.scp"
gzip -dc "$@" |
    lattice-to-post --acoustic-scale=0.0769230769 ark:- ark:- |
    weight-silence-post 0 1:2:3:4:5 "$model/final.mdl" ark:- "ark,scp:$tmp/post,$tmp/post.scp"
gmm-est-fmllr --fmllr-update-type=full --spk2utt="ark:$data/spk2utt" \\
    "$model/final.mdl" "scp:$tmp/lda.scp" "scp:$tmp/post.scp" "ark:$tmp/trans"
transform-feats --utt2spk="ark:$data/utt2spk" "ark:$tmp/trans" "scp:$tmp/lda.scp" \\
    "ark,scp:$tmp/adapt,$tmp/adapt.scp"
"""

_DECODE = """
source ./path.sh >&2 || exit 1
set -eo pipefail
model=$1
job=$2
gmm-latgen-faster --allow-partial=true --acoustic-scale=0.0769230769 \\
    --beam=12 --lattice-beam=7 --max-active=7000 \\
    "$model/final.mdl" "$model/HCLG.fst" "scp:$job.scp" ark:- |
    gzip -c > "$job.gz"
"""


def _keys(path):
    return sorted(row.split()[0] for row in path.read_text().splitlines())


def decode(root: Path, split: str, *, nj: int = 1) -> Path:
    if not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*", split) or nj < 1:
        raise ValueError("Expected a simple split name and positive job count")
    root = Path(root).resolve()
    data = root / "data" / split
    base = root / "exp" / "vox"
    source = base / f"decode_vox_{split}"
    count = int((source / "num_jobs").read_text())
    shards = [source / f"lat.{i + 1}.gz" for i in range(count)]
    keys = _keys(data / "feats.scp")
    if count < 1 or not keys or len(keys) != len(set(keys)) or keys != _keys(data / "utt2spk"):
        raise ValueError("Invalid initial jobs or utterance IDs")
    cache = root.parent / "voxforge"
    prepare(cache)
    out = base / f"decode_adapt_{split}"
    graph = base / "graph_adapt"
    out.mkdir(parents=True, exist_ok=True)
    graph.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as tmp:
        work = Path(tmp)
        with (out / "adapt.log").open("w") as log:
            subprocess.run(
                ["bash", "-c", _ADAPT, "adapt", cache, data, work, *shards],
                cwd=root,
                stderr=log,
                check=True,
            )
        if any(_keys(work / name) != keys for name in ("post.scp", "adapt.scp")):
            raise ValueError("Incomplete VoxForge posteriors or adapted features")
        features = (work / "adapt.scp").read_text().splitlines()
        jobs = min(nj, len(features))

        def run(i):
            job = work / f"lat.{i + 1}"
            Path(f"{job}.scp").write_text("\n".join(features[i::jobs]) + "\n")
            with (out / f"decode.{i + 1}.log").open("w") as log:
                subprocess.run(
                    ["bash", "-c", _DECODE, "decode", cache, job], cwd=root, stderr=log, check=True
                )

        with ThreadPoolExecutor(max_workers=jobs) as pool:
            list(pool.map(run, range(jobs)))
        shutil.copyfile(cache / "words.txt", work / "words.txt")
        (work / "words.txt").replace(graph / "words.txt")
        for i in range(jobs):
            shard = work / f"lat.{i + 1}.gz"
            shard.replace(out / shard.name)
        (work / "num_jobs").write_text(f"{jobs}\n")
        (work / "num_jobs").replace(out / "num_jobs")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("split")
    parser.add_argument("--nj", type=int, default=1)
    print(decode(**vars(parser.parse_args())))
