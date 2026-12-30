import lzma
import struct
import subprocess

import pytest

from experiments.asr import small_graph as graph
from experiments.asr import small_graph_en as english


def _trigram():
    # Histories are (), BOS, a, b, ab, ba. At (ab,a) the next state is ba.
    # At (ab,b) there is no bb history, so fall back to b. #0 outputs epsilon.
    states = [
        [(1, 2), (2, 3)],
        [(1, 2), (3, 0)],
        [(2, 4), (3, 0)],
        [(1, 5), (3, 0)],
        [(1, 5), (2, 3), (3, 3)],
        [(2, 4), (3, 2)],
    ]
    data = english._PREFIX + struct.pack("<Qqqq", 0, 1, len(states), 0)
    for i, row in enumerate(states):
        data += struct.pack("<fQ", float("inf") if not i else i / 7, len(row))
        for label, dest in row:
            data += struct.pack("<iifi", label, label if label != 3 else 0, i * 0.3, dest)
    return data


def _language(root):
    lang = root / "data/lang_books"
    (lang / "phones").mkdir(parents=True)
    for name in graph._FILES:
        (lang / name).write_bytes(_trigram() if name == "G.fst" else name.encode())
    return lang


def test_trigram_suffix_round_trip_and_refuse_unsupported_topology(tmp_path):
    lang = _language(tmp_path)
    packed = english.encode(lang)
    assert english.decode(packed) == _trigram()
    assert len(packed) < len(_trigram())
    with pytest.raises(ValueError, match="payload length"):
        english.decode(packed[:-1])
    with pytest.raises(ValueError, match="VectorFst"):
        english.decode(b"corrupt")
    # Change the last backoff destination, which must equal the suffix.
    (lang / "G.fst").write_bytes(_trigram()[:-4] + bytes(4))
    with pytest.raises(ValueError, match="topology"):
        english.encode(lang)


def test_isolated_rebuild(tmp_path, monkeypatch):
    root, source, dst = tmp_path / "original", tmp_path / "seed", tmp_path / "new"
    lang = _language(root)
    expected = {name: (lang / name).read_bytes() for name in graph._FILES}
    with pytest.raises(ValueError, match="budget"):
        graph.pack(root, source, budget=1)
    assert not source.exists()
    graph.pack(root, source)
    root.rename(tmp_path / "away")
    (dst / "exp/sat").mkdir(parents=True)

    def run(args, *, cwd, check):
        assert check and cwd == dst.resolve()
        assert args[0] == "utils/mkgraph.sh" and args[2] == "exp/sat"
        assert all((cwd / args[1] / k).read_bytes() == v for k, v in expected.items())
        (cwd / args[1] / "tmp").mkdir()
        out = cwd / args[3]
        out.mkdir()
        (out / "HCLG.fst").write_bytes(b"compiled")

    monkeypatch.setattr(subprocess, "run", run)
    restored = graph.unpack(source, dst, tmp_path)
    assert restored == dst / "data/lang_books"
    assert all((restored / k).read_bytes() == v for k, v in expected.items())
    assert (dst / "exp/sat/graph_direct/HCLG.fst").read_bytes() == b"compiled"
    assert {p.name for p in dst.iterdir()} == {"data", "exp"}
    with pytest.raises(FileExistsError):
        graph.unpack(source, dst, tmp_path)


def test_verify_grammar_before_compilation(tmp_path):
    root, source, dst = tmp_path / "original", tmp_path / "seed", tmp_path / "new"
    _language(root)
    path = graph.pack(root, source)
    # A valid XZ frame can still contain a mismatched symbol table.
    data = lzma.decompress(path.read_bytes()).replace(b"words.txt", b"drops.txt")
    path.write_bytes(lzma.compress(data))
    with pytest.raises(ValueError, match="differ"):
        graph.unpack(source, dst, tmp_path)
    assert not (dst / "data/lang_books").exists()
