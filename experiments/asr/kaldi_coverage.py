"""Offline English dev diagnostic only. Oracle paths are never recognizer outputs."""

import argparse
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from . import kaldi_score
from .kaldi_setup import BASE

_ORACLE = """
source ./path.sh >&2 || exit 1
set -o pipefail
ref=$1
shift
gzip -dc -- "$@" | lattice-oracle ark:- "ark:$ref" ark,t:-
"""


def _references(data, words):
    # Reserve an absent word ID so OOV references cannot accidentally match <unk>.
    symbols = kaldi_score._words(words)
    ids = {word: index for index, word in symbols.items() if word}
    oov = max(symbols) + 1
    return "".join(
        " ".join([key, *(str(ids.get(token.casefold(), oov)) for token in transcript)]) + "\n"
        for key, transcript in kaldi_score._keyed(data / "text").items()
    )


def diagnostic(root, lm):
    if lm not in ("lm3", "direct", "large_direct", "vox", "adapt"):
        raise ValueError("Expected one of the English development graphs")
    root = Path(root).resolve()
    data = root / "data/dev"
    base = root / "exp" / ("vox" if lm in ("vox", "adapt") else "sat")
    directory = base / f"decode_{lm}_dev"
    words = (
        root / "data/lang_large" if lm == "large_direct" else base / f"graph_{lm}"
    ) / "words.txt"
    jobs = int((directory / "num_jobs").read_text())
    if jobs < 1:
        raise ValueError("No lattices")
    shards = [directory / f"lat.{i + 1}.gz" for i in range(jobs)]
    with TemporaryDirectory() as tmp:
        ref, oracle = Path(tmp) / "refs", Path(tmp) / "oracle"
        ref.write_text(_references(data, words))
        with oracle.open("wb") as output:
            subprocess.run(
                ["bash", "-c", _ORACLE, "coverage", ref, *shards],
                cwd=root,
                stdout=output,
                check=True,
            )
        if kaldi_score._keyed(oracle).keys() != kaldi_score._keyed(ref).keys():
            raise ValueError("Incomplete oracle diagnostic")
        rows = kaldi_score.read(data, words, oracle)
    return sum(r[3] for r in rows), sum(r[1] for r in rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    root = parser.parse_args().base / "en"
    print("Reference-assisted dev diagnostic only. Not a recognition result.")
    for lm in ("lm3", "direct", "large_direct", "vox", "adapt"):
        errors, total = diagnostic(root, lm)
        print(lm, f"{errors}/{total} oracle edits")


if __name__ == "__main__":
    main()
