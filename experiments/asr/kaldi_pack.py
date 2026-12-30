"""Build a source-only command with python -m experiments.asr.kaldi_pack runs/scale/asr.pyz.

Run python asr.pyz [listen|causal] --help. Use --base /path/to/cache/kaldi
from another working directory. Python 3.12, NumPy, Kaldi/OpenFst, recipes
and prepared .cache/{kaldi,asr} assets remain external. The outer ZIP
compresses the source ZIP as one stream so related modules share a dictionary.
"""

from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo

SOURCE = Path(__file__).resolve().parent
MODULES = [
    "acoustic",
    "aishell_train",
    "align",
    "arpa",
    "decode",
    "english_text",
    "g2p",
    "kaldi_books",
    "kaldi_causal",
    "kaldi_charlm",
    "kaldi_compare",
    "kaldi_context",
    "kaldi_data",
    "kaldi_decode",
    "kaldi_full",
    "kaldi_fusion",
    "kaldi_gate",
    "kaldi_large",
    "kaldi_lexicon",
    "kaldi_listen",
    "kaldi_lm",
    "kaldi_mandarin",
    "kaldi_mbr",
    "kaldi_news",
    "kaldi_paired",
    "kaldi_recipe",
    "kaldi_refresh",
    "kaldi_rescore",
    "kaldi_scale_decode",
    "kaldi_scaled",
    "kaldi_score",
    "kaldi_setup",
    "kaldi_vote",
    "kaldi_vox",
    "kaldi_vox_adapt",
    "listen",
    "mandarin_text",
    "mixture",
    "pinyin_rules",
    "pronounce",
    "speech",
]

MAIN = b"""import argparse
import sys
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

command = sys.argv.pop(1) if sys.argv[1:2] in (["listen"], ["causal"]) else "listen"
parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
parser.add_argument("--base", type=Path, default=Path.cwd() / ".cache/kaldi")
args, _ = parser.parse_known_args()
with TemporaryDirectory(prefix="kaldi-app-") as tmp:
    with ZipFile(sys.argv[0]) as app, ZipFile(BytesIO(app.read("source.zip"))) as source:
        source.extractall(tmp)
    # The original modules locate their two caches relative to experiments/asr/.
    cache = Path(tmp) / ".cache"
    cache.mkdir()
    base = args.base.absolute()
    (cache / "kaldi").symlink_to(base, target_is_directory=True)
    (cache / "asr").symlink_to(base.parent / "asr", target_is_directory=True)
    sys.path.insert(0, tmp)
    sys.dont_write_bytecode = True
    sys.argv[0] += " " + command
    if "--help" in sys.argv or "-h" in sys.argv:
        print("Commands: listen (default), causal. Use --base DIR/kaldi with assets in DIR/asr.")
    if command == "causal":
        from experiments.asr.kaldi_causal import main
    else:
        from experiments.asr.kaldi_listen import main
    main()
"""


def _zip(files, compression):
    data = BytesIO()
    with ZipFile(data, "w") as output:
        for name, content in sorted(files.items()):
            info = ZipInfo(name)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            output.writestr(info, content, compress_type=compression, compresslevel=9)
    return data.getvalue()


def archive():
    files = {"experiments/__init__.py": b"", "experiments/asr/__init__.py": b""}
    for module in MODULES:
        files[f"experiments/asr/{module}.py"] = (SOURCE / f"{module}.py").read_bytes()
    return _zip({"__main__.py": MAIN, "source.zip": _zip(files, ZIP_STORED)}, ZIP_DEFLATED)


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    path = parser.parse_args().output
    if path.suffix != ".pyz" or path.is_symlink():
        parser.error("Output must be a regular .pyz file")
    path.parent.mkdir(parents=True, exist_ok=True)
    print(path, path.write_bytes(archive()), "bytes of compressed Python source only")


if __name__ == "__main__":
    main()
