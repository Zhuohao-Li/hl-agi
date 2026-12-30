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


def build(output, english_bytes):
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
        for lang, codec in (("zh", small_zh), ("en", small_en)):
            root = BASE / small_run.ROOTS[lang]
            small_graph.pack(root, assets / f"{lang}_graph")
            budget = english_bytes if lang == "en" else 15_000_000
            codec.pack(root, assets / f"{lang}_lm", budget=budget)
        app = Path(tmp) / "model.pyz"
        counts = _write(app, assets)
        app.replace(output)
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--english-bytes", type=int, default=47_500_000)
    args = parser.parse_args()
    sizes = build(args.output, args.english_bytes)
    print(dict(sizes), sizes.total(), "bytes")
