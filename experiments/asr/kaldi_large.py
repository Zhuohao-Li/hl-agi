"""Build the less pruned OpenSLR 11 trigram, or rescore existing English lattices.

Source: https://www.openslr.org/11/ (LibriSpeech language models, public domain).
"""

import argparse
import gzip
import re
import shutil
import subprocess
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from .kaldi_setup import BASE
from .speech import CACHE

URL = "https://www.openslr.org/resources/11/3-gram.pruned.1e-7.arpa.gz"
SHA256 = "71dd880667cb6ea3942bb1982988c91fb1208839a21911eeec7e31c857c4bdfb"
FILE = CACHE / "librispeech_lm" / URL.rsplit("/", 1)[1]
SOURCES = {"direct": ("books", "large_direct"), "lm3": ("lm3", "large")}


def prepare() -> Path:
    if not FILE.is_file():
        with urlopen(URL, timeout=120) as response:
            data = response.read(35_000_000)
        if sha256(data).hexdigest() != SHA256:
            raise ValueError("Unexpected OpenSLR 11 trigram")
        FILE.parent.mkdir(exist_ok=True, parents=True)
        FILE.write_bytes(data)
    if sha256(FILE.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Changed OpenSLR 11 trigram")
    return FILE


def _run(root: Path, *args):
    subprocess.run(
        ["bash", "-c", 'source ./path.sh >&2 && exec "$@"', "large", *args],
        cwd=root,
        check=True,
    )


def build(root: Path = BASE / "en") -> Path:
    """Compile G.fst with the original word IDs and return the language directory."""
    from . import kaldi_books

    root = Path(root)
    base, target = root / "data/lang", root / "data/lang_large"
    with (root / "data/local/dict/lexicon.txt").open(encoding="utf-8") as lexicon:
        words = {row.split()[0] for row in lexicon if row.strip()}
    with gzip.open(prepare(), "rt", encoding="utf-8") as source:
        model = kaldi_books.restrict(source, words)
    if not target.exists():
        shutil.copytree(base, target)
    if (base / "words.txt").read_bytes() != (target / "words.txt").read_bytes():
        raise ValueError("Incompatible lang_large word IDs")
    with TemporaryDirectory(dir=target.resolve()) as tmp:
        src, fst = Path(tmp) / "large.arpa", Path(tmp) / "G.fst"
        src.write_text(model, encoding="utf-8")
        _run(
            root,
            "arpa2fst",
            "--disambig-symbol=#0",
            "--read-symbol-table=data/lang_large/words.txt",
            src,
            fst,
        )
        if not fst.stat().st_size:
            raise ValueError("Empty large language graph")
        fst.replace(target / "G.fst")
    return target


def rescore(root: Path, split: str, source: str = "direct") -> Path:
    """Replace the original LM costs without decoding audio or reading reference text."""
    if source not in SOURCES or not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*", split):
        raise ValueError("Expected direct or lm3 and a simple split name")
    root = Path(root)
    old, suffix = SOURCES[source]
    before, after = Path(f"data/lang_{old}"), Path("data/lang_large")
    base = Path("exp/sat")
    src, dst = base / f"decode_{source}_{split}", base / f"decode_{suffix}_{split}"
    words = (root / before / "words.txt").read_bytes()
    for folder in (after, base / f"graph_{source}"):
        if not words or (root / folder / "words.txt").read_bytes() != words:
            raise ValueError(f"Incompatible word IDs for {folder}")
    jobs = int((root / src / "num_jobs").read_text())
    if jobs < 1:
        raise ValueError("Expected at least one lattice job")
    _run(
        root,
        "steps/lmrescore.sh",
        "--mode",
        "5",
        "--skip-scoring",
        "true",
        "--cmd",
        "run.pl",
        before,
        after,
        Path("data") / split,
        src,
        dst,
    )
    output = root / dst
    if int((output / "num_jobs").read_text()) != jobs or any(
        not (output / f"lat.{i}.gz").stat().st_size for i in range(1, jobs + 1)
    ):
        raise ValueError("Incomplete rescored lattices")
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=BASE / "en")
    parser.add_argument("--split", help="Rescore this split. Omit to build the language graph.")
    parser.add_argument("--source", choices=SOURCES, default="direct")
    args = parser.parse_args(argv)
    print(build(args.root) if args.split is None else rescore(args.root, args.split, args.source))


if __name__ == "__main__":
    main()
