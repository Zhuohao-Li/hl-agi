"""Synthetic CTX4 round trips. No training archive or speech recordings required."""

import gzip
import lzma
import shutil
import struct
import subprocess

import numpy as np
import pytest

from experiments.asr import kaldi_setup, small_context, small_en, small_lex
from experiments.asr import small_extended as ext
from experiments.asr import small_extended_build as build
from experiments.asr.test_small_lex import _fixture

BINS = kaldi_setup.BASE / "env/bin"


def _assets(path, monkeypatch):
    seed = _fixture(path, monkeypatch)
    archive = path / "tiny.arpa.gz"
    with gzip.open(archive, "wt") as f:
        f.write(r"""\1-grams:
-1 CAT -0.2
-9 <s> -0.3
-2 </s>
-2 KAT -0.1
\2-grams:
-0.3 <s> CAT -0.3
-0.5 <s> KAT -0.1
-0.7 KAT CAT -0.2
-0.6 CAT KAT -0.2
-0.5 KAT </s>
-0.3 CAT CAT
-0.5 CAT </s>
\3-grams:
-0.6 <s> CAT KAT
-0.3 <s> CAT CAT
-0.5 <s> KAT CAT
-0.4 KAT CAT </s>
-0.3 CAT KAT </s>
\4-grams:
-0.5 <s> CAT CAT </s>
\end\
""")
    return seed, archive


def _bundle(path, seed, archive, *, amount=4, budget=None):
    compact = path / "compact"
    small_en.pack(seed, compact, coverage=True)
    graph = seed / "data/lang_books"
    small_lex.pack_pairs(
        archive,
        path,
        compact,
        graph / "words.txt",
        extended=True,
        lexicon=path / "lex.txt",
        amount=amount,
        trigrams=4,
        budget=budget,
    )
    root = path / f"restored-{len(list(path.glob('restored-*')))}"
    shutil.copytree(graph, root / "data/lang_books")
    lm = small_en.unpack(compact, root, None) / "G.carpa"
    payload = (path / small_lex.PAIRS).read_bytes()
    binding = small_lex._binding(path, lm)
    assert payload.startswith(binding + (b"CTX4" if budget is None else b"CTX5"))
    if budget is not None:
        assert len(payload) <= budget
    return root, lm, payload[len(binding) :]


def test_pack_recomputes_pair_priority_on_new_restored_core(tmp_path, monkeypatch):
    seed, archive = _assets(tmp_path, monkeypatch)

    def winner():
        root, lm, payload = _bundle(tmp_path, seed, archive, amount=1)
        _, costs, _, _ = small_lex._extension(tmp_path, root / "data/lang_books/words.txt")
        rank, _, _ = ext.rank_words(small_en._read(lm), costs)
        _, _, length, _, _ = ext.HEADER.unpack_from(payload)
        start = ext.HEADER.size
        a, _, _ = ext._decode_pairs(payload[start : start + length], rank, len(rank) - len(costs))
        return a.item(), root

    initial, first = winner()
    assert initial in (2, 4)
    # Deliberately increase the other history's gain without changing the vocabulary.
    seed_lm = seed / "data/lang_fourgram/G.carpa"
    _, states, addr = small_en._read(seed_lm)
    with seed_lm.open("r+b") as f:
        f.seek(states.offset + 4 * (addr[6 - initial] + 1))
        f.write(struct.pack("<f", -3.75))
    updated, _ = winner()
    assert updated == 6 - initial
    with pytest.raises(ValueError, match="Wrong context"):
        small_lex.unpack(tmp_path, first, bin_dir=BINS)


@pytest.mark.parametrize("budget", [None, 30000])
def test_native_unchanged_fourgram_and_new_trigrams(tmp_path, monkeypatch, budget):
    if not all((BINS / name).exists() for name in ["fstcompile", "lattice-lmrescore-const-arpa"]):
        pytest.skip("Kaldi not installed")
    seed, archive = _assets(tmp_path, monkeypatch)
    root, lm, _ = _bundle(tmp_path, seed, archive, budget=budget)
    # The decoder only receives the seed and context, never either training source.
    archive.rename(tmp_path / "offline.arpa.gz")
    (tmp_path / "lex.txt").rename(tmp_path / "offline.dict")
    small_lex.unpack(tmp_path, root, bin_dir=BINS)
    assert (lm.parent / "aliases.fst").stat().st_size
    _, state, addr = small_en._read(lm)
    _, ids, _, child = small_en._children(state, addr[4:5])
    assert ids.tolist() == [2, 6]
    _, ids, lp, _ = small_en._children(state, child[:1])
    assert ids.tolist() == [2, 6] and lp.tolist() == [-0.5, -1.5]
    result = subprocess.run(
        [BINS / "lattice-lmrescore-const-arpa", "ark:-", lm, "ark,t:-"],
        input="old \n0 1 2 0,0,1\n1 2 2 0,0,2\n2 0,0,\n\nnew \n0 1 6 0,0,1\n1 2 2 0,0,2\n2 0,0,\n\n",
        text=True,
        capture_output=True,
        check=True,
    )
    old, new = result.stdout.strip().split("\n\n")
    assert float(old.split()[-1].split(",")[0]) == pytest.approx(0.75)
    assert float(new.splitlines()[2].split()[3].split(",")[0]) == pytest.approx(1.25)
    assert float(new.split()[-1].split(",")[0]) == pytest.approx(1.0)


def test_invalid_seed_or_payload_preserves_cache(tmp_path, monkeypatch):
    seed, archive = _assets(tmp_path, monkeypatch)
    graph = seed / "data/lang_books"
    with pytest.raises(ValueError, match="lexicon"):
        small_lex.pack_pairs(archive, tmp_path, tmp_path, graph / "words.txt", extended=True)
    root, lm, payload = _bundle(tmp_path, seed, archive)
    original = lm.read_bytes()
    _, costs, _, _ = small_lex._extension(tmp_path, root / "data/lang_books/words.txt")
    for broken in [payload[:6], payload[:4] + bytes(32) + payload[36:], payload[: ext.HEADER.size]]:
        with pytest.raises(ValueError):
            small_context.restore(lm, tmp_path / "output", costs, broken, bin_dir=BINS)
    assert not (tmp_path / "output").exists()
    assert not (lm.parent / "aliases.fst").exists()
    assert lm.read_bytes() == original
    (tmp_path / "lex.txt").write_text("substituted dictionary")
    with pytest.raises(ValueError, match="checksum"):
        _bundle(tmp_path, seed, archive)


def test_rank_coding_handles_high_ids_and_three_word_positions():
    rank = np.arange(100100, dtype="i4")[::-1]
    src = np.array([1, 1, 70000, 70000], dtype="i4")
    dst = np.array([65536, 99999, 1, 80000], dtype="i4")
    lp = np.array([-0.5, -1.25, -4.5, -10.75], dtype="f4")
    got = ext._decode_pairs(build._encode_pairs(src, dst, lp, rank), rank, 65536)
    for actual, expected in zip(got, (src, dst, lp), strict=True):
        np.testing.assert_array_equal(actual, expected)
    records = (src, dst, np.array([3, 80005, 2, 3]), lp)
    data = build._encode_trigrams(records, rank, len(rank) - 65536)
    decoded = ext._decode_trigrams(data, rank, len(rank) - 65536)
    assert sorted(zip(*decoded, strict=True)) == sorted(zip(*records, strict=True))
    with pytest.raises(ValueError, match="Malformed"):
        ext._decode_trigrams(data[:-1], rank, len(rank) - 65536)
    dst[1] = dst[0]
    with pytest.raises(ValueError, match="repeated"):
        ext._decode_pairs(build._encode_pairs(src, dst, lp, rank), rank, 65536)


def test_alias_and_compound_rules_use_training_evidence_only():
    labels = {"rain": 1, "bow": 2, "rainbow": 3, "rainy": 4}
    paths = {"rain": "R EY N", "bow": "B AW", "rainbow": "R EY N B OW", "rainy": "R EY N IY"}
    assert not build._compounds(paths, {}, labels).size
    variants = {"bow": ["B OW"], "rain": ["R EY N IY"], "rainy": ["R EY N"]}
    compounds = build._compounds(paths, variants, labels)
    assert compounds.tolist() == [[1, 2, 3]]
    visits = np.log(np.array([1, 100, 50, 120, 5]))
    weak = build._dominant(compounds, visits, np.log([0.4]))
    strong = build._dominant(compounds, visits, np.log([0.02]))
    assert not lzma.decompress(weak)
    assert struct.unpack("<III", lzma.decompress(strong)) == (1, 2, 3)
    aliases = build._aliases(paths, variants, labels, visits)
    assert struct.unpack("<II", lzma.decompress(aliases)) == (4, 1)


def test_native_transducer_keeps_original_and_costs_each_alternative(tmp_path):
    if not all((BINS / x).exists() for x in ("fstcompile", "lattice-compose")):
        pytest.skip("Kaldi not installed")
    fst = tmp_path / "aliases.fst"
    alias = lzma.compress(struct.pack("<II", 4, 1))
    merge = lzma.compress(struct.pack("<III", 1, 2, 3))
    ext._compile_graph(alias, 5, fst, BINS / "fstcompile", merge)
    out = subprocess.run(
        [BINS / "lattice-compose", "ark:-", fst, "ark,t:-"],
        input="alias \n0 1 4 2,4,1\n1 0,0,\n\njoin \n0 1 1 0,0,1\n1 2 2 0,0,2\n2 0,0,\n\n",
        text=True,
        check=True,
        capture_output=True,
    )
    one, two = out.stdout.strip().split("\n\n")

    def labels(block):
        return {
            int(a[2]): float(a[3].split(",")[0])
            for a in map(str.split, block.splitlines())
            if len(a) == 4
        }

    assert labels(one) == {1: 3, 4: 2}
    assert {1, 2, 3} <= labels(two).keys()
