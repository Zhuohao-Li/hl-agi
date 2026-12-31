"""Compile the bilingual toolset on Apple Silicon using only installed files.

The executable selects the Kaldi or OpenFst command by its invocation name.
Every alias points to this executable. All original Kaldi entry points are
compiled separately so a command still starts with fresh process state.
"""

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

from .kaldi_setup import BASE, COMMIT, SHA256
from .small_native import BIN, COMMANDS, KALDI, LIB

LIBS = {
    "base": "kaldi-math kaldi-error io-funcs kaldi-utils timer",
    "matrix": (
        "kaldi-matrix kaldi-vector packed-matrix sp-matrix tp-matrix matrix-functions qr "
        "srfft compressed-matrix sparse-matrix optimization"
    ),
    "util": (
        "text-utils kaldi-io kaldi-holder kaldi-table parse-options simple-options "
        "simple-io-funcs kaldi-semaphore kaldi-thread"
    ),
    "feat": (
        "feature-functions feature-mfcc mel-computations wave-reader pitch-functions "
        "resample signal feature-window"
    ),
    "hmm": "hmm-topology transition-model hmm-utils posterior",
    "gmm": "diag-gmm diag-gmm-normal am-diag-gmm model-common decodable-am-diag-gmm",
    "tree": "event-map context-dep clusterable-classes cluster-utils build-tree-utils",
    "transform": "cmvn transform-common fmllr-diag-gmm basis-fmllr-diag-gmm",
    "lat": (
        "kaldi-lattice lattice-functions lattice-functions-transition-model sausages "
        "push-lattice minimize-lattice determinize-lattice-pruned"
    ),
    "lm": "arpa-file-parser arpa-lm-compiler const-arpa-lm",
    "fstext": "push-special kaldi-fst-io context-fst grammar-context-fst",
    "decoder": "lattice-faster-decoder decoder-wrappers grammar-fst",
}


def _sources(base, work):
    """Retrieve exactly the selected upstream sources from the pinned local archive."""
    units = [
        f"{folder}/{name}.cc" for folder, names in (KALDI | LIBS).items() for name in names.split()
    ]
    tree = f"kaldi-{COMMIT}"
    required = {f"{tree}/src/{file}" for file in units} | {f"{tree}/COPYING"}
    with (base / "recipe.tar.gz").open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SHA256:
            raise ValueError("Unexpected local Kaldi archive")
        stream.seek(0)
        with tarfile.open(fileobj=stream, mode="r:gz") as archive:
            for item in archive:
                header = item.name.startswith(f"{tree}/src/") and item.name.endswith((".h", ".inc"))
                if item.isfile() and (item.name in required or header):
                    archive.extract(item, work, filter="data")
                    required.discard(item.name)
    if required:
        raise ValueError(f"Missing Kaldi sources: {sorted(required)}")
    return work / tree / "src", units


def _driver(work):
    """Keep C++ main's implicit return value. Assign distinct Mach-O names at link time."""
    driver = work / "main.cc"
    declarations = ["#include <string>", "int fst_main(int, char **);"]
    branches = [
        "int main(int argc, char **argv) {",
        "  std::string name = argv[0];",
        "  name.erase(0, name.rfind('/') + 1);",
    ]
    for name in (name for group in KALDI.values() for name in group.split()):
        sym = "cmd_" + name.replace("-", "_")
        signature = f'(int, char **) asm("_{sym}");'
        (work / f"{name}.h").write_text(f"int main{signature}\n")
        declarations.append(f"int {sym}{signature}")
        branches.append(f'  if (name == "{name}") return {sym}(argc, argv);')
    branches.extend(("  return fst_main(argc, argv);", "}"))
    driver.write_text("\n".join(declarations + branches) + "\n")
    return driver


def _engine(base, work, target):
    env = base / "env"
    src, units = _sources(base, work)
    library = target / LIB
    binary = target / BIN
    licenses = target / "licenses"
    for folder in (library.parent, binary.parent, licenses):
        folder.mkdir(parents=True)
    (metadata,) = (env / "conda-meta").glob("openfst-1.8.4-*.json")
    install = json.loads(metadata.read_bytes())
    package = Path(install["link"]["source"])
    shutil.copy(env / LIB, library)
    shutil.copyfile(src.parent / "COPYING", licenses / "Kaldi.COPYING")
    shutil.copyfile(package / "info/licenses/COPYING", licenses / "OpenFst.COPYING")
    (licenses / "NOTICES").write_text(
        f"Kaldi, revision {COMMIT}, Apache License 2.0.\n"
        "Kaldi source files are compiled as one executable by renaming main functions at build time.\n"
        "OpenFst 1.8.4, Copyright 2005-2024 Google LLC, Apache License 2.0.\n"
        "OpenFst StdArc adapters use the upstream C++ headers and unmodified libfst.26.dylib.\n"
        "See Kaldi.COPYING for Apache License 2.0 text and attribution.\n"
    )
    adapter = work / "native_fst.cc"
    shutil.copyfile(Path(__file__).with_name("native_fst.cc"), adapter)
    driver = _driver(work)
    compiler = shutil.which("clang++")
    if not compiler:
        raise FileNotFoundError("Expected Apple clang++")
    cfg = dict(os.environ, TMPDIR=str(work), CLANG_MODULE_CACHE_PATH=str(work / "modules"))
    flags = [
        "-std=c++17",
        "-Oz",
        "-DNDEBUG",
        "-g0",
        "-fvisibility=hidden",
        "-fvisibility-inlines-hidden",
        "-ffunction-sections",
        "-fdata-sections",
        "-Wno-deprecated-declarations",
        "-DHAVE_CLAPACK",
        "-DOPENFST_VER=10804",
        "-DKALDI_DOUBLEPRECISION=0",
        f'-DKALDI_VERSION="{COMMIT[:7]}"',
        f"-ffile-prefix-map={src}=kaldi/src",
        f"-ffile-prefix-map={env}/include=openfst/include",
        f"-ffile-prefix-map={adapter}=native/fst4.cc",
        f"-I{src}",
        f"-I{env}/include",
    ]
    sources = [driver, adapter, *(src / name for name in units)]
    objects = []
    for i, path in enumerate(sources, 1):
        print(f"[{i}/{len(sources)}] {path.name}", flush=True)
        obj = work / f"part{i}.o"
        extra = []
        if path.parent.name in KALDI:
            extra = ["-Werror=return-type", "-include", work / f"{path.stem}.h"]
        # These two commands define private helpers with the same external
        # names as their non-basis siblings. Keep the two implementations apart.
        if path.stem in ("gmm-est-basis-fmllr", "gmm-est-basis-fmllr-gpost"):
            extra.append("-DAccumulateForUtterance=AccumulateBasisForUtterance")
        subprocess.run(
            [compiler, *flags, *extra, "-c", path, "-o", obj], check=True, env=cfg, cwd=work
        )
        objects.append(obj)
    subprocess.run(
        [
            compiler,
            *objects,
            library,
            "-Wl,-dead_strip,-dead_strip_dylibs,-x,-rpath,@executable_path/../lib,-rpath,/usr/lib",
            "-framework",
            "Accelerate",
            "-o",
            binary,
        ],
        check=True,
        env=cfg,
        cwd=work,
    )
    for name in COMMANDS:
        (binary.parent / name).symlink_to(binary.name)
    for path in [binary, library]:
        linked = subprocess.check_output(["otool", "-L", path], text=True, env=cfg, cwd=work)
        for line in linked.splitlines()[1:]:
            dep = line.strip().split(" (compatibility")[0]
            if not dep.startswith(("/usr/lib/", "/System/Library/")) and dep not in (
                "@rpath/" + Path(LIB).name,
                "@rpath/libc++.1.dylib",
            ):
                raise ValueError(f"Unexpected native dependency: {dep}")


def build(base, destination):
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise ValueError("The bundled native command set targets Apple Silicon macOS")
    if destination.is_symlink() or destination.exists():
        raise FileExistsError(destination)
    destination = destination.resolve()
    if destination.is_relative_to(base.resolve()):
        raise ValueError("Keep deployment files outside the installed Kaldi environment")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        work = Path(temp)
        target = work / "native"
        _engine(base.resolve(), work, target)
        size = sum(
            p.stat().st_size for p in target.rglob("*") if p.is_file() and not p.is_symlink()
        )
        target.rename(destination)
    return size


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--base", type=Path, default=BASE)
    args = parser.parse_args()
    print("native_regular_file_bytes", build(args.base, args.destination))
