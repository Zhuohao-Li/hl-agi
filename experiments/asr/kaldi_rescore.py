"""Replace the pruned training trigram with a larger LM in existing Kaldi lattices."""

import argparse
import re
import subprocess
from pathlib import Path

LMS = ("books", "dense")


def rescore(root, model, split, lm="books"):
    """Run mode 5 without scoring or reading reference text. Return the lattice directory."""
    root = Path(root)
    if not all(re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*", s) for s in (model, split)):
        raise ValueError("Expected simple model and split names")
    if lm not in LMS:
        raise ValueError("Expected books or dense for rescoring")
    old, new = Path("data/lang_lm3"), Path(f"data/lang_{lm}")
    base = Path("exp") / model
    source = base / f"decode_lm3_{split}"
    target = base / f"decode_{lm}_{split}"

    # lmrescore.sh only warns on a mismatch. The same integer must denote
    # the same symbol in both LMs and in the graph that produced the lattices.
    words = (root / old / "words.txt").read_bytes()
    for directory in (new, base / "graph_lm3"):
        path = root / directory / "words.txt"
        if not words or path.read_bytes() != words:
            raise ValueError(f"{path} differs from {old}/words.txt")
    jobs = int((root / source / "num_jobs").read_text())
    if jobs < 1:
        raise ValueError("Expected at least one decoding job")

    # lattice-lmrescore-pruned projects both FSTs internally. No external
    # fstproject syntax or acoustic-model-specific transforms are needed.
    subprocess.run(
        [
            "bash",
            "-c",
            'source ./path.sh >&2 && exec "$@"',
            "rescore",
            "steps/lmrescore.sh",
            "--mode",
            "5",
            "--skip-scoring",
            "true",
            "--cmd",
            "run.pl",
            old,
            new,
            Path("data") / split,
            source,
            target,
        ],
        cwd=root,
        check=True,
    )
    output = root / target
    if int((output / "num_jobs").read_text()) != jobs or any(
        not (output / f"lat.{i}.gz").stat().st_size for i in range(1, jobs + 1)
    ):
        raise ValueError("Incomplete rescored lattices")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Kaldi working directory, e.g. .cache/kaldi/en")
    parser.add_argument("model")
    parser.add_argument("split")
    parser.add_argument("--lm", choices=LMS, default="books")
    print(rescore(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()
