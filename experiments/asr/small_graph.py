"""Build an English or Mandarin decoding graph from a compact language seed.

pack selects the recognizer's own vocabulary and grammar. unpack restores them
without training inputs. Compiling a graph requires the matching SAT tree and
transition model plus Kaldi's mkgraph.sh. The large, derived HCLG is a local
runtime cache and is never part of the seed.
"""

import hashlib
import lzma
import struct
import subprocess
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

from . import small_graph_compact, small_graph_en, small_graph_zh

_FILES = (
    "words.txt",
    "phones.txt",
    "phones/silence.csl",
    "phones/disambig.int",
    "phones/optional_silence.int",
    "L_disambig.fst",
    "G.fst",
)
_LANG = {b"EN": "lang_books", b"ZH": "lang_dense"}


def _digest(folder, grammar=None):
    h = hashlib.sha256()
    for name in _FILES:
        data = grammar if grammar is not None and name == "G.fst" else (folder / name).read_bytes()
        h.update(struct.pack("<I", len(data)))
        h.update(data)
    return h.digest()


def pack(root: Path, output: Path, budget=15_000_000, *, english_grammar=None):
    """Write one graph seed. Refuse ambiguous language roots or a budget overrun."""
    languages = [k for k, v in _LANG.items() if (root / "data" / v / "G.fst").is_file()]
    if len(languages) != 1:
        raise ValueError("Expected exactly one first-pass grammar")
    tag = languages[0]
    folder = root / "data" / _LANG[tag]
    codec = small_graph_en if tag == b"EN" else small_graph_zh
    encoded = codec.encode(folder)
    grammar = None
    if english_grammar is not None:
        if tag != b"EN":
            raise ValueError("Expected an English grammar")
        if english_grammar == "shared":
            grammar = encoded = small_graph_compact.shared_seed(encoded)
        else:
            encoded = small_graph_compact.quantize(encoded, english_grammar)
            grammar = codec.decode(small_graph_compact.expand(encoded))
    stream = BytesIO()
    stream.write(b"HLG1" + tag + _digest(folder, grammar))
    for name in _FILES:
        data = encoded if name == "G.fst" else (folder / name).read_bytes()
        stream.write(struct.pack("<I", len(data)))
        stream.write(data)
    packed = lzma.compress(stream.getvalue())
    if len(packed) > budget:
        raise ValueError(f"Graph seed needs {len(packed)} bytes, budget {budget}")
    output.mkdir(parents=True, exist_ok=True)
    target = output / "graph.xz"
    with target.open("xb") as file:
        file.write(packed)
    return target


def mkgraph(root: Path, lang_dir: Path):
    """Compile in a private directory so a failed build cannot leave a stale HCLG."""
    root = root.resolve()
    target = root / "exp/sat/graph_direct"
    if target.exists() or target.is_symlink():
        raise FileExistsError(target)
    with TemporaryDirectory(dir=root) as tmp:
        work = Path(tmp)
        lang, graph = work / "lang", work / "graph"
        (lang / "phones").mkdir(parents=True)
        for name in _FILES:
            (lang / name).symlink_to((lang_dir / name).resolve(strict=True))
        subprocess.run(
            ["utils/mkgraph.sh", lang.relative_to(root), "exp/sat", graph.relative_to(root)],
            cwd=root,
            check=True,
        )
        if not (graph / "HCLG.fst").stat().st_size:
            raise ValueError("Empty decoding graph")
        graph.rename(target)
    return target


def unpack(source: Path, root: Path, bin_dir: Path, *, compile_graph=True):
    """Restore language files and, by default, compile against root/exp/sat."""
    stream = BytesIO(lzma.decompress((source / "graph.xz").read_bytes()))
    if stream.read(4) != b"HLG1" or (tag := stream.read(2)) not in _LANG:
        raise ValueError("Unknown graph seed format")
    digest = stream.read(32)
    folder = root / "data" / _LANG[tag]
    if folder.exists() or folder.is_symlink():
        raise FileExistsError(folder)
    folder.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder.parent) as tmp:
        stage = Path(tmp) / "lang"
        (stage / "phones").mkdir(parents=True)
        for name in _FILES:
            size = int.from_bytes(stream.read(4), "little")
            data = stream.read(size)
            if not size or len(data) != size:
                raise ValueError(f"Invalid seed record for {name}")
            if name != "G.fst":
                (stage / name).write_bytes(data)
            elif tag == b"EN":
                if data.startswith(small_graph_compact.SHARED):
                    if compile_graph:
                        raise ValueError("Shared grammar requires the expanded English lexicon")
                    # This verified seed is consumed before lexicon expansion.
                    (stage / name).write_bytes(data)
                else:
                    if data.startswith(small_graph_compact.QUANTIZED):
                        data = small_graph_compact.expand(data)
                    (stage / name).write_bytes(small_graph_en.decode(data))
            else:
                small_graph_zh.decode(data, stage, bin_dir)
        if stream.read() or _digest(stage) != digest:
            raise ValueError("Reconstructed graph inputs differ from original files")
        if compile_graph:
            mkgraph(root, stage)
        stage.rename(folder)
    return folder
