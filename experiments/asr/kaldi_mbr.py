"""Decode saved Kaldi lattices by minimum Bayes risk, without reading references."""

import argparse
import math
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

# For a path with N words, posterior mass is proportional to
# exp(-(graph_cost + acoustic_cost / lmwt + N * wip) / temperature).
# Scale both costs *after* adding the word penalty so temperature alone
# cannot change the ordering of complete paths.
_MBR = """
source ./path.sh >&2 || exit 1
set -o pipefail
lmwt=$1
wip=$2
scale=$3
shift 3
gzip -dc -- "$@" |
    lattice-scale --inv-acoustic-scale="$lmwt" ark:- ark:- |
    lattice-add-penalty --word-ins-penalty="$wip" ark:- ark:- |
    lattice-mbr-decode --lm-scale="$scale" --acoustic-scale="$scale" ark:- ark,t:-
"""


def decode(decode_dir, *, lmwt=12, wip=0, temperature=1, root=None) -> Path:
    """Return hyp_mbr.txt containing one utterance ID and its word IDs per line.

    By default infer the recipe root from ROOT/exp/MODEL/decode_LM_SPLIT.
    With an explicit root, relative decode directories are relative to that root.
    """
    if not all(map(math.isfinite, (lmwt, wip, temperature))) or lmwt <= 0 or temperature <= 0:
        raise ValueError("Expected positive finite lmwt and temperature, and finite wip")
    directory = Path(decode_dir)
    if root is None:
        directory = directory.absolute()
        root = directory.parent.parent.parent
    else:
        root = Path(root).absolute()
        directory = root / directory
    jobs = int((directory / "num_jobs").read_text())
    if jobs < 1:
        raise ValueError("Expected a positive number of lattice jobs")
    # Ignore stale higher-numbered shards when reusing a decode directory.
    shards = [directory / f"lat.{i}.gz" for i in range(1, jobs + 1)]
    target = directory / "hyp_mbr.txt"
    with TemporaryDirectory(dir=directory) as tmp:
        output = Path(tmp) / target.name
        with output.open("wb") as stream:
            subprocess.run(
                ["bash", "-c", _MBR, "mbr", str(lmwt), str(wip), str(1 / temperature), *shards],
                cwd=root,
                stdout=stream,
                check=True,
            )
        output.replace(target)
    return target


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("decode_dir", type=Path, help="Directory with num_jobs and lat.JOB.gz")
    parser.add_argument("--root", type=Path, help="Kaldi recipe directory containing path.sh")
    parser.add_argument("--lmwt", type=float, default=12, help="Inverse acoustic scale")
    parser.add_argument("--wip", type=float, default=0, help="Word insertion penalty")
    parser.add_argument("--temperature", type=float, default=1, help="Posterior temperature")
    print(decode(**vars(parser.parse_args(argv))))


if __name__ == "__main__":
    main()
