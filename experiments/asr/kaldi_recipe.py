"""Run local, CPU-only Kaldi training stages and compile conventional decoding graphs."""

import argparse
import shutil
import subprocess
from pathlib import Path

from .kaldi_setup import BASE

MODELS = ("mono", "tri1", "tri2", "sat")
LMS = ("lm2", "lm3", "books", "dense", "words")


def run(root, *command):
    subprocess.run(
        ["bash", "-c", 'source ./path.sh && exec "$@"', "recipe", *command], cwd=root, check=True
    )


def features(root, lang, split, nj):
    folder = root / "data" / split
    if not (folder / "wav.scp").is_file():
        raise FileNotFoundError(f"Prepare {folder} with experiments.asr.kaldi_data")
    nj = min(nj, len((folder / "spk2utt").read_text().splitlines()))
    if nj < 1:
        raise ValueError("Expected at least one job and a nonempty split")
    args = (f"data/{split}", f"exp/mfcc/{split}", "mfcc")
    script = "make_mfcc_pitch" if lang == "zh" else "make_mfcc"
    run(root, f"steps/{script}.sh", "--nj", str(nj), *args)
    run(root, "steps/compute_cmvn_stats.sh", *args)
    if len((folder / "feats.scp").read_text().splitlines()) != len(
        (folder / "wav.scp").read_text().splitlines()
    ):
        raise ValueError("Some utterances are missing features")


def dictionary(root, lang, name=""):
    run(
        root,
        "utils/prepare_lang.sh",
        "--position-dependent-phones",
        "false" if lang == "zh" else "true",
        f"data/local/dict{name}",
        "<unk>",
        f"data/local/lang{name}",
        f"data/lang{name}",
    )


def prepare(root, lang, nj):
    from . import kaldi_data, kaldi_lexicon

    for split in ("train", "dev"):
        kaldi_data.export(lang, root, split)
        features(root, lang, split, nj)
    kaldi_lexicon.build(lang, root)
    dictionary(root, lang)


def grammar(root, lang, lm):
    from . import kaldi_books, kaldi_lm

    if lm not in LMS:
        raise ValueError("Unknown language model")
    target = root / "data" / f"lang_{lm}"
    if lm == "books":
        if lang != "en":
            raise ValueError("Books are English only")
        path = kaldi_books.build(root, order=3)
    elif lm == "dense":
        if lang != "zh":
            raise ValueError("Dense character trigrams are Mandarin only")
        path = kaldi_lm.build(
            lang, root, order=3, min_bigram=1, min_trigram=1, output=root / "data/local/dense.arpa"
        )
    elif lm == "words":
        if lang != "zh":
            raise ValueError("Phrase lexicon is Mandarin only")
        from . import kaldi_words

        path = kaldi_words.build(root)
        dictionary(root, lang, "_words")
        for file in ("phones.txt", "topo"):
            if (root / "data/lang" / file).read_bytes() != (target / file).read_bytes():
                raise ValueError("Phrase lexicon disagrees with the training phone IDs")
    else:
        path = kaldi_lm.build(lang, root, order=int(lm[-1]), min_bigram=3, min_trigram=None)
    if lm != "words":
        shutil.copytree(root / "data/lang", target, dirs_exist_ok=True, symlinks=True)
    run(
        root,
        "arpa2fst",
        "--disambig-symbol=#0",
        f"--read-symbol-table={target}/words.txt",
        path.resolve(),
        target / "G.fst",
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("lang", choices=("zh", "en"))
    p.add_argument("action", choices=("prepare", "features", "grammar", "train", "graph"))
    p.add_argument("--base", default=BASE, type=Path)
    p.add_argument("--nj", type=int, default=6)
    p.add_argument("--model", choices=MODELS, default="sat")
    p.add_argument("--lm", choices=LMS, default="lm3")
    p.add_argument(
        "--split",
        choices=("train", "dev", "check", "fresh", "holdout", "fresh_spk", "holdout_spk"),
        default="dev",
    )
    args = p.parse_args()
    root = args.base.resolve() / args.lang
    if args.action == "prepare":
        prepare(root, args.lang, args.nj)
    elif args.action == "features":
        features(root, args.lang, args.split, args.nj)
    elif args.action == "grammar":
        grammar(root, args.lang, args.lm)
    elif args.action == "train":
        run(root, "bash", Path(__file__).resolve().with_name("kaldi_train.sh"), str(args.nj))
    else:
        # Reserve decode_books_* and decode_dense_* for rescored lattices.
        graph = "direct" if args.lm in ("books", "dense") else args.lm
        run(
            root,
            "utils/mkgraph.sh",
            f"data/lang_{args.lm}",
            f"exp/{args.model}",
            f"exp/{args.model}/graph_{graph}",
        )


if __name__ == "__main__":
    main()
