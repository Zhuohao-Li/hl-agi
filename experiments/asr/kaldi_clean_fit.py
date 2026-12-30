"""Train a larger English SAT model on LibriSpeech clean speech only.

Start with the verified 100-hour partition and its deep/en LDA projection.
New phone alignments and Gaussian parameters live in clean460/en. The old
first-pass grammar stays fixed so changes to reranking can be measured separately.
"""

import argparse
import hashlib
import shutil
from pathlib import Path

from . import (
    kaldi_audit,
    kaldi_data,
    kaldi_recipe,
    kaldi_refresh,
    kaldi_setup,
    kaldi_train_lexicon,
    kaldi_tree,
    kaldi_variants,
    libri_360,
    sentences,
)

SEED = "7f4f53d7baa36c21d41df4b481c829beb52f3bb8754660c1ebbf1b7d1bdbfbaa"
COMBINED = "7347fa994a620b9f861da954e475f2a3870de0a634f66a0a19663263441cf273"
TRAIN_TEXT = "37776f718d93b86690cfea938c73be44851be03899f1558cec2ba9a2a7d025b8"
WORK = "clean460/en"
GRAPH = "variants/en/deep/expand/data/lang_books"


def transcripts(root):
    """Use the normalized training words only, without utterance IDs."""
    raw = (root / "data/train/text").read_bytes()
    if hashlib.sha256(raw).hexdigest() != TRAIN_TEXT:
        raise ValueError("Changed clean-460 training text")
    return (row.split(maxsplit=1)[1] for row in raw.decode().splitlines())


def completed_sat(base):
    """Both the speaker transforms and the original alignment model come from this run."""
    root = base / WORK
    sat = root / "exp/sat"
    stamp = (root / "train.sha256").read_bytes()
    if stamp.strip() != COMBINED.encode() or (sat / ".complete").read_bytes() != stamp:
        raise ValueError("Incomplete clean-460 training run")
    return sat


def _seed(base):
    """Recheck the exact recording IDs, decoded samples and labels of the earlier fit."""
    folder = base / "wide/en/data/train"
    wav, ids, text = (kaldi_audit._table(folder / n) for n in ("wav.scp", "id_map.tsv", "text"))
    if wav.keys() != ids.keys() or text.keys() != ids.keys():
        raise ValueError("Incomplete train-clean-100 export")
    digest = hashlib.sha256()
    rows, pcm = [], set()
    for utt, key in ids.items():
        path = Path(wav[utt]).resolve(strict=True)
        samples = sentences._pcm_digest(path)
        digest.update(f"{key}\t{samples}\t{text[utt]}\n".encode())
        pcm.add(samples)
        rows.append((path, text[utt], key.split("-")[0], key))
    if digest.hexdigest() != SEED or len(pcm) != len(ids):
        raise ValueError("Changed train-clean-100 audio or transcript")
    return rows, pcm


def _check_partitions(seed, extra):
    readers = {r[2] for r in seed}
    new = {r[2] for r in extra}
    if readers & new or "460" in readers | new:
        raise ValueError("Repeated or held-out training speaker")
    if (len(seed), len(readers), len(extra), len(new)) != (28413, 250, 104014, 921):
        raise ValueError("Unexpected number of speakers or training examples")


def _manifest(audio, pcm):
    digest = hashlib.sha256()
    digest.update(bytes.fromhex(SEED))
    for i in range(libri_360.SHARDS):
        data = (audio / f"{i:04}/manifest.tsv").read_bytes()
        for line in data.decode().splitlines():
            if line.split("\t")[1] in pcm:
                raise ValueError("Repeated audio across training partitions")
        digest.update(data)
    return digest.hexdigest()


def prepare(base, audio, lexicon):
    root = base / WORK
    if root.exists() or root.is_symlink():
        raise FileExistsError(root)
    seed = base / "deep/en/exp/sat"
    if (seed / ".complete").read_bytes() != (base / "wide/en/train.sha256").read_bytes():
        raise ValueError("Mismatched seed model")
    earlier, pcm = _seed(base)
    print(f"Verified {len(earlier)} seed recordings", flush=True)
    stamp = _manifest(audio, pcm)
    if stamp != COMBINED:
        raise ValueError("Unexpected train-clean-360 transcripts or PCM inventory")
    extra = list(libri_360.records(audio))
    _check_partitions(earlier, extra)
    if _manifest(audio, pcm) != stamp:
        raise ValueError("Training manifest changed during verification")
    print(f"Verified {len(extra)} new recordings, combined SHA256 {stamp}", flush=True)
    kaldi_setup.configure(root, "en", base / "source", base / "env/bin")
    kaldi_refresh.link(seed, root / "exp/seed")
    n, speakers = kaldi_data.write_rows("en", root, "train", earlier + extra)
    transcripts(root)
    stats = kaldi_train_lexicon.build(
        root / "data/train/text",
        base / "en/data/local/dict",
        lexicon,
        root / "data/local/dict",
    )
    print(f"{n} recordings, {speakers} speakers, lexicon {stats}", flush=True)
    kaldi_recipe.dictionary(root, "en")
    grammar = root / "data/lang_books"
    shutil.copytree(base / GRAPH, grammar, ignore=shutil.ignore_patterns("tmp"))
    for other in (base / "deep/en/data/lang", grammar):
        kaldi_variants.check_phones(root / "data/lang", other)
    (root / ".sat-only").touch()
    (root / "train.sha256").write_text(stamp + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("prepare", "features", "align", "fit", "graph", "all"))
    p.add_argument("--base", type=Path, default=kaldi_setup.BASE)
    p.add_argument("--audio", type=Path, help="Converted libri_360 output directory")
    p.add_argument("--lexicon", type=Path, help="OpenSLR 11 librispeech-lexicon.txt")
    p.add_argument("--jobs", type=int, default=11)
    args = p.parse_args()
    if args.jobs <= 0:
        p.error("Expected positive jobs")
    base = args.base.resolve()
    root = base / WORK
    if args.stage in ("prepare", "all"):
        if not args.audio or not args.lexicon:
            p.error("Preparation requires --audio and --lexicon")
        prepare(base, args.audio.resolve(), args.lexicon.resolve())
    if (
        not (root / ".sat-only").is_file()
        or (root / "train.sha256").read_text().strip() != COMBINED
    ):
        raise ValueError("Training inputs are incomplete")
    if args.stage in ("features", "all"):
        kaldi_recipe.features(root, "en", "train", args.jobs)
    if args.stage in ("align", "all"):
        kaldi_refresh.align(root, args.jobs)
    if args.stage in ("fit", "all"):
        kaldi_tree.train(root, nj=args.jobs, sat=(5000, 100000))
    if args.stage in ("graph", "all"):
        kaldi_tree.graph(root, "en")


if __name__ == "__main__":
    main()
