"""Decode new SAT models against exactly the same waveforms as the seed model."""

import argparse
from pathlib import Path

from . import (
    kaldi_decode,
    kaldi_large,
    kaldi_recipe,
    kaldi_refresh,
    kaldi_rescore,
    kaldi_vox,
    kaldi_vox_adapt,
)
from .kaldi_setup import BASE

SPLITS = ("dev", "validation", "confirm", "holdout", "fresh", "check", "blind", "official")
SYSTEMS = ("seed", "speed", "scale", "mmi", "tree", "wide", "corpus", "deep", "context")


def directory(base, system, lang):
    if system not in SYSTEMS or lang not in ("zh", "en"):
        raise ValueError("Unknown acoustic model or language")
    return base / lang if system == "seed" else base / system / lang


def mmi_workspace(base, lang):
    """Decode with SAT transforms and a discriminatively trained final pass."""
    trained = directory(base, "scale", lang)
    stamp = (trained / "train.sha256").read_text()
    for model in ("sat", "mmi"):
        if not stamp.strip() or (trained / "exp" / model / ".complete").read_text() != stamp:
            raise ValueError("Mismatch between MMI and SAT training manifests")
    root = kaldi_refresh.workspace(base, lang, "mmi")
    for name in ("train.sha256", "exp/mmi/final.mdl"):
        kaldi_refresh.link(trained / name, root / name)
    sat = trained / "exp/sat"
    for name in (
        "tree",
        "phones.txt",
        "final.mat",
        "final.mdl",
        "final.alimdl",
        "splice_opts",
        "cmvn_opts",
        ".complete",
        *(p.name for p in sat.glob("graph_*")),
    ):
        kaldi_refresh.link(sat / name, root / "exp/sat" / name)
    return root


def keys(file):
    items = [row.split()[0] for row in file.read_text().splitlines()]
    if not items or len(set(items)) != len(items):
        raise ValueError(f"Empty or repeated key in {file}")
    return set(items)


def inputs(source, target):
    # The seed features are absolute paths into its MFCC archives. Do not
    # share split_data.sh's mutable per-job directories or any reference text.
    ids = keys(source / "wav.scp")
    for name in ("feats.scp", "utt2spk"):
        if keys(source / name) != ids:
            raise ValueError(f"Feature or speaker mismatch in {source / name}")
    if keys(source / "spk2utt") != keys(source / "cmvn.scp"):
        raise ValueError("Missing CMVN statistics")
    if source == target:
        return
    for name in ("wav.scp", "feats.scp", "utt2spk", "spk2utt", "cmvn.scp"):
        kaldi_refresh.link(source / name, target / name)


def decode(base, system, lang, split, nj, *, graphs=None, shared_only=False):
    if split not in SPLITS or nj < 1:
        raise ValueError("Expected a known evaluation split and a positive job count")
    if shared_only and (system != "seed" or graphs):
        raise ValueError("Shared features require the seed workspace without graph selection")
    if graphs is not None and (lang != "zh" or graphs not in ("direct", "words")):
        raise ValueError("Optional graph selection is for Mandarin direct or direct + words")
    root = mmi_workspace(base, lang) if system == "mmi" else directory(base, system, lang)
    seed = base / lang
    data = seed / "data" / split
    jobs = min(nj, len(keys(data / "spk2utt")))
    if system == "seed" and not (data / "cmvn.scp").exists():
        kaldi_recipe.features(seed, lang, split, jobs)
    if root != seed:
        marker = (root / "exp/sat/.complete").read_text()
        if not marker.strip() or marker != (root / "train.sha256").read_text():
            raise ValueError("Mismatched acoustic training manifest")
    inputs(data, root / "data" / split)
    if lang == "en":
        if seed == root:
            kaldi_vox.decode(root, split, nj=jobs)
            kaldi_vox_adapt.decode(root, split, nj=jobs)
        else:
            for lm in ("lang_full", "lang_fourgram"):
                if (seed / "data" / lm).is_dir():
                    kaldi_refresh.link(seed / "data" / lm, root / "data" / lm)
            # Independent VoxForge passes use the same input features for all systems.
            for name in ("vox", "adapt"):
                for item in (f"graph_{name}", f"decode_{name}_{split}"):
                    kaldi_refresh.link(seed / "exp/vox" / item, root / "exp/vox" / item)
    if shared_only:
        return
    options = {"mmi": True} if system == "mmi" else {}
    kaldi_decode.decode(root, "sat", "direct", split, sat=True, nj=jobs, **options)
    if lang == "en":
        kaldi_large.rescore(root, split)
    elif graphs != "direct":
        if graphs is None:
            kaldi_decode.decode(root, "sat", "lm3", split, sat=True, nj=jobs, **options)
        kaldi_decode.decode(root, "sat", "words", split, sat=True, nj=jobs, **options)
    if lang == "zh" and graphs is None:
        kaldi_rescore.rescore(root, "sat", split, lm="dense")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lang", choices=("zh", "en"))
    parser.add_argument("system", choices=SYSTEMS)
    parser.add_argument("splits", nargs="+", choices=SPLITS)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--nj", type=int, default=5)
    parser.add_argument(
        "--shared-only",
        action="store_true",
        help="Prepare seed features and English VoxForge lattices only",
    )
    parser.add_argument(
        "--graphs", choices=("direct", "words"), help="Mandarin direct only or direct plus words"
    )
    args = parser.parse_args()
    for split in args.splits:
        decode(
            args.base.resolve(),
            args.system,
            args.lang,
            split,
            args.nj,
            graphs=args.graphs,
            shared_only=args.shared_only,
        )
        stage = "Prepared" if args.shared_only else "Decoded"
        print(f"{stage} {args.system} {args.lang} {split}", flush=True)


if __name__ == "__main__":
    main()
