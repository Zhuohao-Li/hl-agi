"""Decode a Kaldi GMM graph and extract word IDs without reading references."""

import argparse
import math
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

# Follow score_kaldi_wer.sh: scale the acoustics before adding a per-word
# graph cost. Keep Kaldi's text archive of integer IDs for kaldi_score.
_BEST = """
source ./path.sh >&2 || exit 1
set -o pipefail
lmwt=$1
wip=$2
shift 2
gzip -dc "$@" |
    lattice-scale --inv-acoustic-scale="$lmwt" ark:- ark:- |
    lattice-add-penalty --word-ins-penalty="$wip" ark:- ark:- |
    lattice-best-path ark:- ark,t:-
"""


def decode(
    root,
    model,
    lm,
    split,
    *,
    sat=False,
    nj=1,
    lmwt=12,
    wip=0,
    reuse=False,
    mmi=False,
    min_count=None,
    first_pass=False,
    basis=False,
):
    """Return the path to hyp.txt. With reuse, only the lattices and path.sh are needed."""
    root = Path(root)
    # The recipe expands these identifiers inside shell commands submitted to run.pl.
    if not all(re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*", s) for s in (model, lm, split)):
        raise ValueError("Expected simple model, language model and split names")
    if nj < 1 or not math.isfinite(lmwt) or lmwt <= 0 or not math.isfinite(wip):
        raise ValueError("Expected positive nj and lmwt and a finite word insertion penalty")
    if mmi and (not sat or reuse):
        raise ValueError("A new SAT decode is required to apply the MMI model")
    if (basis or first_pass) and (not sat or reuse):
        raise ValueError("Speaker adaptation requires a new SAT decode")
    if basis and min_count is not None:
        raise ValueError("The basis estimator sets its own frame count")
    if min_count is not None and (type(min_count) is not int or min_count <= 0 or not sat or reuse):
        raise ValueError("A positive integer frame count requires a new SAT decode")
    base = Path("exp") / model
    out = base / f"decode_{lm}_{split}"
    if not reuse:
        script = "steps/decode_fmllr.sh" if sat else "steps/decode.sh"
        command = [script]
        if basis:
            from . import small_adapt

            graph = root / base / f"graph_{lm}"
            if not (graph / "basis.mat").is_file():
                raise FileNotFoundError("Missing speaker basis")
            refine = (graph / "refine").is_file()
            recipe = small_adapt.recipe((root / script).read_text(), repeat=refine)
            command = ["bash", "-c", recipe, script]
        if min_count is not None:
            # Kaldi's recipe exposes the transform type but not the frame threshold.
            # Pass an in-memory copy to bash so concurrent jobs keep their own defaults.
            source = (root / script).read_text()
            marker = "--fmllr-update-type=$fmllr_update_type"
            if source.count(marker) != 2:
                raise ValueError("Expected both fMLLR estimation passes")
            source = source.replace(marker, f"{marker} --fmllr-min-count={min_count}")
            command = ["bash", "-c", source, script]
        options = ["--skip-scoring", "true", "--cmd", "run.pl", "--nj", str(nj)]
        options += ["--beam", "13", "--lattice-beam", "7"]
        if first_pass:
            options += ["--si-dir", str(out) + ".si"]
        if mmi:
            # Keep the Gaussian correspondences of the alignment and adaptation models.
            options += ["--final-model", "exp/mmi/final.mdl"]
        subprocess.run(
            [
                "bash",
                "-c",
                'source ./path.sh >&2 && exec "$@" >&2',
                "decode",
                *command,
                *options,
                base / f"graph_{lm}",
                Path("data") / split,
                out,
            ],
            cwd=root,
            check=True,
        )

    # A smaller rerun may leave higher-numbered shards from a previous job.
    jobs = int((root / out / "num_jobs").read_text())
    if jobs < 1 or (not reuse and jobs != nj):
        raise ValueError("Unexpected decoder job count")
    shards = [out / f"lat.{j}.gz" for j in range(1, jobs + 1)]
    target = root / out / "hyp.txt"
    with TemporaryDirectory(dir=target.parent) as tmp:
        archive = Path(tmp) / "hyp.txt"
        with archive.open("wb") as stream:
            subprocess.run(
                ["bash", "-c", _BEST, "extract", str(lmwt), str(wip), *shards],
                cwd=root,
                stdout=stream,
                check=True,
            )
        archive.replace(target)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Kaldi working directory containing path.sh")
    parser.add_argument("model")
    parser.add_argument("lm")
    parser.add_argument("split")
    parser.add_argument("--sat", action="store_true", help="Run speaker-adapted fMLLR decoding")
    parser.add_argument("--nj", type=int, default=1, help="Jobs, at most the number of speakers")
    parser.add_argument(
        "--lmwt", type=float, default=12, help="Inverse acoustic scale (default 12)"
    )
    parser.add_argument("--wip", type=float, default=0, help="Word insertion penalty (default 0)")
    parser.add_argument("--reuse", action="store_true", help="Reweight existing lattices only")
    parser.add_argument("--min-count", type=int, help="Minimum speech frame weight for fMLLR")
    print(decode(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()
