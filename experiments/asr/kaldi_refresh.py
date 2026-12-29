"""Isolate a warm-started GMM fit and rebuild transcript alignments for new speech."""

from pathlib import Path

from . import kaldi_recipe, kaldi_setup


def link(source, target):
    source = source.resolve(strict=True)
    if target.exists() or target.is_symlink():
        if target.resolve() != source:
            raise ValueError(f"Refusing to replace {target}")
        return
    target.parent.mkdir(exist_ok=True, parents=True)
    target.symlink_to(source)


def workspace(base, lang, name="scale"):
    """Only share immutable input directories. Features and lattices stay separate."""
    source = base / lang
    root = base / name / lang
    kaldi_setup.configure(root, lang, base / "source", base / "env/bin")
    link(source / "exp/sat", root / "exp/seed")
    for d in (
        "lang",
        "lang_lm3",
        *(("lang_words", "lang_dense") if lang == "zh" else ("lang_books", "lang_large")),
    ):
        link(source / "data" / d, root / "data" / d)
    if lang == "en":
        link(base / "voxforge", root.parent / "voxforge")
    return root


def align(root, nj):
    kaldi_recipe.run(
        root,
        "steps/align_fmllr.sh",
        "--cmd",
        f"run.pl --max-jobs-run {nj}",
        "--nj",
        str(nj),
        "data/train",
        "data/lang",
        "exp/seed",
        "exp/ali",
    )


def fit(root):
    kaldi_recipe.run(root, "bash", Path(__file__).resolve().with_name("kaldi_refresh.sh"))
