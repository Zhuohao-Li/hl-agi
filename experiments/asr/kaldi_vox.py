"""Decode English MFCCs with the VoxForge bMMI GMM and CMU Sphinx 2013 trigram.

Source: https://github.com/alumae/kaldi-gstreamer-server (sample_worker.yaml).
The bundled tri2b_mmi_b0.05 is separate from Kaldi's LibriSpeech SAT recipe.
Use Kaldi online GMM defaults for the 4+4 frame context and 1/13 acoustic scale.
Mean normalization uses each complete recording independently.
"""

import argparse
import hashlib
import re
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

REV = "daafb0bb6490c6775ac263871d52bab9d8ef4ea6"
URL = (
    f"https://raw.githubusercontent.com/alumae/kaldi-gstreamer-server/{REV}/"
    "test/models/english/voxforge/tri2b_mmi_b0.05/"
)
FILES = {
    "final.mat": "70cad0ba1e753afe4c78dc1a2536dbb02e1b4f33ad0a7b5b02838ffdca73319a",
    "final.mdl": "0abe642a6e34af3885f61e00987ef73bd83a17e193ff6270a20921e4d749570e",
    "words.txt": "b07f88901673b2933f84f5464938c70902148041024ee1548b3ea9b35131673a",
    "HCLG.fst": "56d21ac2ac9d94f4eac16ae41a9aaafb5a6815146be6a2fef62eec9f430da6c5",
}

_DECODE = """
source ./path.sh >&2 || exit 1
set -eo pipefail
model=$1
job=$2
compute-cmvn-stats "scp:$job.scp" "ark:$job.stats"
apply-cmvn "ark:$job.stats" "scp:$job.scp" ark:- |
    splice-feats --left-context=4 --right-context=4 ark:- ark:- |
    transform-feats "$model/final.mat" ark:- ark:- |
    gmm-latgen-faster --allow-partial=true --acoustic-scale=0.0769230769 \\
        --beam=12 --lattice-beam=7 --max-active=7000 \\
        "$model/final.mdl" "$model/HCLG.fst" ark:- ark:- |
    gzip -c > "$job.gz"
"""


def _hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare(cache: Path) -> None:
    """Cache only the four pinned decoder files, verifying them before use."""
    cache.mkdir(parents=True, exist_ok=True)
    for name, expected in FILES.items():
        target = cache / name
        if target.is_file() and _hash(target) == expected:
            continue
        with TemporaryDirectory(dir=cache) as tmp:
            pending = Path(tmp) / name
            with urlopen(URL + name, timeout=120) as response, pending.open("wb") as stream:
                shutil.copyfileobj(response, stream)
            if _hash(pending) != expected:
                raise ValueError(f"SHA-256 mismatch for {name}")
            pending.replace(target)


def decode(root: Path, split: str, *, nj: int = 1) -> Path:
    """Write lattices compatible with kaldi_decode.decode(root, 'vox', 'vox', split, reuse=True)."""
    if not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*", split) or nj < 1:
        raise ValueError("Expected a simple split name and positive job count")
    root = Path(root).resolve()
    data = root / "data" / split
    feats = (data / "feats.scp").read_text().splitlines()
    speakers = {row.split()[1] for row in (data / "utt2spk").read_text().splitlines()}
    jobs = min(nj, len(speakers), len(feats))
    if not jobs:
        raise ValueError("No features or speakers to decode")
    cache = root.parent / "voxforge"
    prepare(cache)
    base = root / "exp" / "vox"
    out = base / f"decode_vox_{split}"
    graph = base / "graph_vox"
    out.mkdir(parents=True, exist_ok=True)
    graph.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as tmp:
        work = Path(tmp)

        def run(i):
            job = work / f"lat.{i + 1}"
            Path(f"{job}.scp").write_text("\n".join(feats[i::jobs]) + "\n")
            with (out / f"decode.{i + 1}.log").open("w") as log:
                subprocess.run(
                    ["bash", "-c", _DECODE, "vox", cache, job], cwd=root, stderr=log, check=True
                )

        with ThreadPoolExecutor(max_workers=jobs) as pool:
            list(pool.map(run, range(jobs)))
        shutil.copyfile(cache / "words.txt", work / "words.txt")
        (work / "words.txt").replace(graph / "words.txt")
        for i in range(1, jobs + 1):
            shard = work / f"lat.{i}.gz"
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
