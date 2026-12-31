"""Install a pinned set of upstream shell recipes into a local Kaldi workspace."""

import argparse
import hashlib
import os
import shlex
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

BASE = Path(__file__).resolve().parents[2] / ".cache" / "kaldi"
COMMIT = "e02e35f0254bb033fab73d1df99fc34123e31d56"
SHA256 = "fd77fa31e8f21ccbc050bd0ee9ab80e3e0d83ad827b4e5a4d9a4cf7144ff62c1"
SOURCE = f"https://codeload.github.com/kaldi-asr/kaldi/tar.gz/{COMMIT}"


def unpack(base):
    """The conda binaries do not include Kaldi's steps and utils directories."""
    base.mkdir(parents=True, exist_ok=True)
    archive = base / "recipe.tar.gz"
    with TemporaryDirectory(dir=base) as tmp:
        work = Path(tmp)
        incoming = archive
        if not archive.is_file():
            incoming = work / archive.name
            subprocess.run(["curl", "--fail", "--location", SOURCE, "-o", incoming], check=True)
        with incoming.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != SHA256:
                raise ValueError("Unexpected upstream Kaldi source")
        if incoming != archive:
            incoming.replace(archive)
        tree = base / "source"
        if not tree.exists():
            with tarfile.open(archive) as files:
                files.extractall(work, filter="data")
            (work / f"kaldi-{COMMIT}").rename(tree)
    return tree


def configure(root, lang, source, bin_dir, *, inference=False):
    if lang not in ("zh", "en"):
        raise ValueError("Expected zh or en")
    root, source, bin_dir = (Path(p).resolve() for p in (root, source, bin_dir))
    # A decoder-only installation need not ship any model initializer.
    gmm = "gmm-latgen-faster" if inference else "gmm-init-mono"
    for exe in (gmm, "fstcompile", "gmm-est-fmllr"):
        if not (bin_dir / exe).is_file() or not os.access(bin_dir / exe, os.X_OK):
            raise FileNotFoundError(f"Missing executable {exe} in --bin {bin_dir}")
    root.mkdir(exist_ok=True, parents=True)
    for part in ("utils", "steps"):
        destination = root / part
        original = source / "egs/wsj/s5" / part
        if not destination.exists():
            destination.symlink_to(original, target_is_directory=True)
        if destination.resolve() != original:
            raise ValueError(f"Existing {part} differs from the specified recipe")
    conf = root / "conf"
    conf.mkdir(exist_ok=True)
    corpus = "aishell" if lang == "zh" else "librispeech"
    for file in ["mfcc.conf", "pitch.conf"] if lang == "zh" else ["mfcc.conf"]:
        shutil.copyfile(source / "egs" / corpus / "s5/conf" / file, conf / file)
    path = os.pathsep.join(
        map(str, (bin_dir, root / "utils", root / "steps", Path(sys.executable).parent))
    )
    (root / "path.sh").write_text(
        f"export KALDI_ROOT={shlex.quote(str(source))}\n"
        f'export PATH={shlex.quote(path)}:"$PATH"\n'
        "export LC_ALL=C\n"
        "export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1\n"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=BASE)
    p.add_argument("--bin", type=Path, help="Directory containing Kaldi and OpenFst binaries")
    args = p.parse_args()
    tree = unpack(args.base)
    for lang in ("zh", "en"):
        configure(args.base / lang, lang, tree, args.bin or args.base / "env/bin")


if __name__ == "__main__":
    main()
