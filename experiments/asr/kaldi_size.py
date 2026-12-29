"""Account for the main files of the uncompressed --lm ensemble recognizer.

This is a payload inventory, excluding the Python/Kaldi runtimes, recipes,
MFCC configs, shared project modules, and all training and evaluation files.
"""

import argparse
from pathlib import Path

from .kaldi_setup import BASE
from .kaldi_vox import FILES

SAT_FILES = ("final.mdl", "final.alimdl", "final.mat", "tree", "cmvn_opts", "splice_opts")


def payload(base, lang):
    if lang not in ("zh", "en"):
        raise ValueError("Expected zh or en")
    root = Path(base) / lang
    sat = root / "exp/sat"
    graphs = ("direct", "lm3", "words") if lang == "zh" else ("direct",)
    lms = ("lm3", "dense") if lang == "zh" else ("books", "large")
    # Count logical file bytes, following final.* symlinks. Include the word
    # symbol tables in every directory where they are used, even if identical.
    paths = {"acoustic": [sat / f for f in SAT_FILES], "graphs": [], "lm": [], "vox": []}
    for graph in graphs:
        directory = sat / f"graph_{graph}"
        for name in ("HCLG.fst", "words.txt", "phones.txt"):
            if not (directory / name).is_file():
                raise FileNotFoundError(directory / name)
        paths["graphs"].extend(p for p in directory.rglob("*") if p.is_file())
    for lm in lms:
        paths["lm"].extend(root / f"data/lang_{lm}" / f for f in ("G.fst", "words.txt"))
    if lang == "en":
        paths["vox"] = [root.parent / "voxforge" / f for f in FILES]
    return {name: sum(path.stat().st_size for path in files) for name, files in paths.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    base = parser.parse_args().base
    scripts = [f for f in Path(__file__).parent.glob("kaldi_*") if f.suffix in (".py", ".sh")]
    print("kaldi_* scripts", len(scripts), sum(f.stat().st_size for f in scripts), "bytes")
    total = 0
    for lang in ("zh", "en"):
        counts = payload(base, lang)
        total += sum(counts.values())
        print(lang, counts, sum(counts.values()), "bytes")
    print("ensemble payload", total, "bytes", f"{total / 2**20:.2f} MiB")


if __name__ == "__main__":
    main()
