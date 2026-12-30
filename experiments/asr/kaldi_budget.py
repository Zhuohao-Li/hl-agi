"""Measure one deployed recognizer by recipe root, e.g. .cache/kaldi/scale/zh gate.

The default counts the SAT package and compiled graph dictionaries as in
kaldi_size, without crawling unrelated files. --runtime-only counts the graph
inputs read by the current decoder and its MFCC/pitch configs instead. Neither
mode includes executables, scripts, training inputs, lattices or recordings.
Bytes are logical file sizes. Symlinks and hard links share one device/inode.
"""

import argparse
from pathlib import Path

from . import kaldi_charlm, kaldi_news, kaldi_size

METHODS = ("gate", "news", "charlm", "full", "fourgram")
GRAPH = ("HCLG.fst", "words.txt", "phones.txt", "phones/silence.csl")
# decode_fmllr checks num_pdfs when present. The phone diagnostics can infer
# optional silence if the file is missing. Other sidecars ship with mkgraph.
CHECKS = ("num_pdfs", "phones/optional_silence.int")
SIDECARS = (
    "disambig_tid.int",
    "phones/align_lexicon.int",
    "phones/align_lexicon.txt",
    "phones/disambig.int",
    "phones/disambig.txt",
    "phones/optional_silence.csl",
    "phones/optional_silence.txt",
    "phones/word_boundary.int",
    "phones/word_boundary.txt",
)


def files(
    root, method, *, vox=True, voxforge=None, news_index=None, runtime_only=False, companion=None
):
    """Yield category, path, bytes once per physical file, failing on missing inputs."""
    if method not in METHODS:
        raise ValueError(f"Unknown recognizer: {method}")
    root = Path(root).resolve()
    sat = root / "exp/sat"
    english = method in ("full", "fourgram")
    parts = {"acoustic": [sat / name for name in kaldi_size.SAT_FILES]}
    if runtime_only:
        parts["features"] = [root / "conf/mfcc.conf"]
        if not english:
            parts["features"].append(root / "conf/pitch.conf")
    # SI and SAT both decode the very same direct HCLG.
    for name in ("direct", "words") if method == "news" else ("direct",):
        graph = sat / f"graph_{name}"
        optional = CHECKS if runtime_only else CHECKS + SIDECARS
        parts[name] = [graph / f for f in GRAPH]
        parts[name].extend(graph / f for f in optional if (graph / f).is_file())
    if method == "news":
        # kaldi_context._paths reads a second word table, not lang_words/G.fst.
        index = Path(news_index) if news_index else kaldi_news.DIRECTORY / kaldi_news.INDEX
        parts["news"] = [root / "data/lang_words/words.txt", index]
    if method == "charlm":
        parts["dense"] = [root / kaldi_charlm.OLD / f for f in ("words.txt", "G.fst")]
        parts["charlm"] = [
            kaldi_charlm.DIRECTORY / f for f in ("G.carpa", "manifest.json", "old.fst")
        ]
    if english:
        # kaldi_full.rescore subtracts the original LM before adding ConstArpa.
        for name, lm in (("books", "G.fst"), (method, "G.carpa")):
            folder = root / f"data/lang_{name}"
            parts[name] = [folder / lm, folder / "words.txt"]
        if vox:
            # Both Vox passes use one four-file package. Expansion workspaces
            # sit several levels below the same cache as the standard model.
            cache = (
                Path(voxforge)
                if voxforge
                else next(
                    (p / "voxforge" for p in root.parents if (p / "voxforge").is_dir()),
                    root.parent / "voxforge",
                )
            )
            parts["vox"] = [cache / name for name in kaldi_size.FILES]
    if companion is not None:
        if method != "charlm" or Path(companion).resolve() == root:
            raise ValueError("A Mandarin blend needs two different charlm models")
        # Deduplicate the common language model and any linked graph files below.
        parts["companion"] = [p for _, p, _ in files(companion, method, runtime_only=runtime_only)]
    seen = set()
    for category, paths in parts.items():
        for path in paths:
            if not path.is_file():
                raise FileNotFoundError(path)
            stat = path.stat()
            identity = stat.st_dev, stat.st_ino
            if identity not in seen:
                seen.add(identity)
                yield category, path, stat.st_size


def payload(root, method, **options):
    """Return byte totals by category in the same style as kaldi_size.payload."""
    result = {}
    for category, _, size in files(root, method, **options):
        result[category] = result.get(category, 0) + size
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Recipe root with exp/sat and data")
    parser.add_argument("method", choices=METHODS)
    parser.add_argument("--no-vox", action="store_false", dest="vox", help="English main path only")
    parser.add_argument("--voxforge", type=Path, help="Override the VoxForge package directory")
    parser.add_argument("--news-index", type=Path, help="Override the compiled news NPZ file")
    parser.add_argument("--runtime-only", action="store_true")
    parser.add_argument("--companion", type=Path, help="Second Mandarin model for charlm fusion")
    parser.add_argument("--list", action="store_true", help="Show the deduplicated file list")
    args = vars(parser.parse_args())
    detail = args.pop("list")
    try:
        if detail:
            for category, path, size in files(**args):
                print(category, size, path)
        counts = payload(**args)
    except (OSError, ValueError) as exc:
        parser.error(f"Cannot measure deployment file: {exc}")
    total = sum(counts.values())
    print(args["method"], counts, total, "bytes", f"{total / 2**20:.2f} MiB")


if __name__ == "__main__":
    main()
