"""Build a bilingual CPU recognizer from prepared training assets. No test inputs."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo

from . import kaldi_pack, small_acoustic, small_recipes, small_run
from .kaldi_setup import BASE

MODULES = (
    *kaldi_pack.MODULES,
    "kaldi_lm",
    "small_acoustic",
    "small_adapt",
    "small_en",
    "small_graph",
    "small_graph_en",
    "small_graph_zh",
    "small_run",
    "small_zh",
)


def _write(app, assets):
    """Store the sources verbatim and reject a package even one byte over budget."""
    with ZipFile(app, "w") as z:
        z.writestr(ZipInfo("__main__.py"), b"from experiments.asr.small_run import main\nmain()\n")
        for pkg in ("experiments", "experiments/asr"):
            z.writestr(ZipInfo(f"{pkg}/__init__.py"), b"")
        for name in MODULES:
            src = kaldi_pack.SOURCE / f"{name}.py"
            z.writestr(ZipInfo(f"experiments/asr/{src.name}"), src.read_bytes())
        for f in sorted(assets.rglob("*")):
            if f.is_symlink():
                raise ValueError("Deployment assets must not contain symlinks")
            if f.is_file():
                z.writestr(ZipInfo(f.relative_to(assets).as_posix()), f.read_bytes())
    return small_run.sizes(app)


def _pack_speaker(assets, name):
    from . import small_adapt

    # The expanded English graph copies the model but not the training archives.
    source = BASE / ("deep/en" if name == "en" else small_run.ROOTS[name]) / "exp/sat"
    model = BASE / small_run.ROOTS[name] / "exp/sat"
    if (source / ".complete").read_bytes() != (model / ".complete").read_bytes():
        raise ValueError("Training transforms do not match this acoustic model")
    (assets / "acoustic" / f"{name}.basis").write_bytes(small_adapt.pack(source))


def build(output, english_bytes, *, adapted=True):
    from . import small_en, small_graph, small_zh

    if output.suffix != ".pyz" or output.is_symlink():
        raise ValueError("Choose a regular .pyz output")
    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        assets = Path(tmp) / "assets"
        small_recipes.pack(BASE / "source", assets / "recipes")
        (assets / "acoustic").mkdir()
        for name, folder in small_run.ROOTS.items():
            data = small_acoustic.pack(BASE / folder / "exp/sat")
            (assets / "acoustic" / f"{name}.sat").write_bytes(data)
            if adapted:
                _pack_speaker(assets, name)
        for lang, codec in (("zh", small_zh), ("en", small_en)):
            root = BASE / small_run.ROOTS[lang]
            small_graph.pack(root, assets / f"{lang}_graph")
            if lang == "en":
                codec.pack(root, assets / "en_lm", budget=english_bytes, coverage=True)
            else:
                codec.pack(root, assets / "zh_lm", budget=15_000_000)
        app = Path(tmp) / "model.pyz"
        counts = _write(app, assets)
        app.replace(output)
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--english-bytes", type=int, default=46_600_000)
    parser.add_argument("--no-basis", action="store_true", help="Omit short-clip speaker bases")
    args = parser.parse_args()
    sizes = build(args.output, args.english_bytes, adapted=not args.no_basis)
    print(dict(sizes), sizes.total(), "bytes")
