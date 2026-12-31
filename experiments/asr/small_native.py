"""Restore the optional shared arm64 speech tools from a trusted zipapp."""

import hashlib
import lzma
import os
import struct

# All entry points share a single executable. Keep the names in the program
# so a data file cannot register arbitrary commands on the recipe search path.
KALDI = {
    "bin": "add-self-loops ali-to-phones am-info copy-matrix make-h-transducer tree-info weight-silence-post",
    "featbin": (
        "apply-cmvn compose-transforms compute-cmvn-stats compute-kaldi-pitch-feats "
        "compute-mfcc-feats copy-feats paste-feats process-kaldi-pitch-feats splice-feats transform-feats"
    ),
    "fstbin": (
        "fstcomposecontext fstdeterminizestar fstisstochastic fstminimizeencoded "
        "fstpushspecial fstrmepslocal fstrmsymbols fsttablecompose"
    ),
    "gmmbin": (
        "gmm-est-basis-fmllr gmm-est-basis-fmllr-gpost gmm-est-fmllr gmm-est-fmllr-gpost "
        "gmm-latgen-faster gmm-post-to-gpost gmm-rescore-lattice"
    ),
    "latbin": (
        "lattice-add-penalty lattice-best-path lattice-combine lattice-compose lattice-copy "
        "lattice-depth-per-frame lattice-determinize-pruned lattice-expand-ngram lattice-lmrescore "
        "lattice-lmrescore-const-arpa lattice-mbr-decode lattice-rmali lattice-scale lattice-to-post"
    ),
    "lmbin": "arpa-to-const-arpa arpa2fst",
}
FST = ("fstarcsort", "fstconvert", "fstcompile", "fstproject")
COMMANDS = tuple(word for group in KALDI.values() for word in group.split()) + FST
BIN = "bin/hl-kaldi"
LIB = "lib/libfst.26.dylib"
LICENSES = ("licenses/Kaldi.COPYING", "licenses/OpenFst.COPYING", "licenses/NOTICES")
PAYLOAD = (BIN + ".xz", LIB + ".xz", *LICENSES)
COPYING = "recipes/COPYING"
KALDI_COPY = "e68f06f3248553b47aa0014d176697c3cabab88395dd073f2887312742fa80b9"


def shared_license(archive):
    """Only the exact COPYING from the pinned Kaldi source may stand in for a second copy."""
    if archive.namelist().count(COPYING) == 1:
        data = archive.read(COPYING)
        if hashlib.sha256(data).hexdigest() == KALDI_COPY:
            return data
    return None


def check_macho(data, name):
    """Reject incompatible CPU architectures and swapped libraries or executables."""
    if len(data) < 32:
        raise ValueError(f"Truncated native tool {name}")
    magic, cpu, _, kind = struct.unpack_from("<4I", data)
    if (magic, cpu, kind) != (0xFEEDFACF, 0x0100000C, 2 if name == BIN else 6):
        raise ValueError(f"Expected arm64 Mach-O for {name}")


def check_commands(folder):
    """Keep a missing local command from silently selecting a host installation."""
    program, library = folder / BIN, folder / LIB
    for file in (program, library):
        if file.resolve() != file or not file.is_file():
            raise ValueError(f"Missing or linked native speech binary: {file.name}")
    if not os.access(program, os.X_OK):
        raise ValueError("Native speech decoder is not executable")
    for name in COMMANDS:
        link = program.parent / name
        if not link.is_symlink() or str(link.readlink()) != program.name:
            raise ValueError(f"Unexpected native command {name}")
    return program, library


def unpack(archive, folder):
    if os.uname().sysname != "Darwin" or os.uname().machine != "arm64":
        raise ValueError("This native speech bundle requires Apple silicon macOS")
    names = [n for n in archive.namelist() if n.startswith("native/")]
    shared = None
    if "native/" + LICENSES[0] not in names:
        shared = shared_license(archive)
        if shared is not None:
            names.append("native/" + LICENSES[0])
    if sorted(names) != sorted("native/" + key for key in PAYLOAD):
        raise ValueError("Incomplete or unexpected native speech tools")
    folder.mkdir()
    for key in PAYLOAD:
        data = (
            shared if key == LICENSES[0] and shared is not None else archive.read("native/" + key)
        )
        name = key.removesuffix(".xz")
        if name != key:
            try:
                data = lzma.decompress(data, format=lzma.FORMAT_XZ)
            except lzma.LZMAError as exc:
                raise ValueError(
                    f"Cannot extract {name}. Check the package digest and Python liblzma "
                    "support for the package's XZ filters (including ARM64 if enabled)"
                ) from exc
            check_macho(data, name)
        elif not data.strip():
            raise ValueError("Missing native license text")
        path = folder / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(data)
    program = folder / BIN
    program.chmod(0o755)
    for word in COMMANDS:
        (program.parent / word).symlink_to(program.name)
    return program.parent
