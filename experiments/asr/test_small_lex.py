import gzip
import hashlib
import shutil
import struct
import subprocess

import numpy as np
import pytest

from experiments.asr import arpa, kaldi_setup, small_en
from experiments.asr import small_lex as lex
from experiments.asr.test_small_en import WORDS, table
from experiments.asr.test_small_graph import _trigram


def test_labels_are_not_truncated_to_16_bits():
    expanded = lex._grammar(_trigram(), 65536, np.array([1.25, 0.5], "<f4"))
    assert struct.unpack_from("<q", expanded, 70)[0] == 4
    assert struct.unpack_from("<IIfI", expanded, 78 + 2 * 16) == (65536, 65536, 1.25, 0)
    assert struct.unpack_from("<IIfI", expanded, 78 + 3 * 16) == (65537, 65537, 0.5, 0)


def test_disambiguate_homophones_and_single_phone_words():
    phones = {"T_S": 1, "K_B": 2, "AE_I": 3, "T_E": 4, "#0": 5}
    limit, data = lex._disambiguate({"x": "K AE T", "a": "T", "cat": "K AE T"}, phones)
    assert limit == 3
    assert data == bytes([1, 0, 2, 3, 4, 6, 0, 2, 3, 4, 7])
    assert lex._disambiguate({"x": "K AE T"}, phones) == (1, bytes([2, 3, 4]))


def test_missing_or_unknown_phones_are_rejected():
    phones = {"SIL": 1, "#0": 2, "#1": 3}
    for invalid in (b"", b"\x04"):
        with pytest.raises(ValueError, match="phone sequence"):
            lex._lexicon(invalid, {"a": 1, "#0": 2}, phones)


def _fixture(tmp_path, monkeypatch):
    root = table(tmp_path)
    graph = root / "data/lang_books"
    (graph / "phones").mkdir(parents=True)
    (graph / "words.txt").hardlink_to(root / "data/lang_fourgram/words.txt")
    (graph / "G.fst").write_bytes(_trigram())
    (graph / "phones.txt").write_text("<eps> 0\nSIL 1\nSPN_S 2\nK_B 3\nAE_I 4\nT_E 5\n#0 6\n#1 7\n")
    (tmp_path / "nonsilence_phones.txt").write_text("K\nAE\nT\n")
    (tmp_path / "lexicon.txt").write_text("<unk> SPN\ncat K AE T\n")
    source = tmp_path / "lex.txt"
    source.write_text("KAT K AE1 T\nSPAM K AE T\n")
    monkeypatch.setattr(lex, "SHA256", hashlib.sha256(source.read_bytes()).hexdigest())
    archive = tmp_path / "arpa.gz"
    with gzip.open(archive, "wt") as out:
        out.write("\\1-grams:\n-2.0 KAT\n-3.0 SPAM\n\\end\\\n")
    monkeypatch.setattr(arpa, "prepare", lambda: archive)
    lex.pack(graph, tmp_path, source, tmp_path, extra=1)
    return root


def test_existing_ids_and_backoff_match_new_grammar(tmp_path, monkeypatch):
    root = _fixture(tmp_path, monkeypatch)
    graph = root / "data/lang_books"
    model = root / "data/lang_fourgram/G.carpa"
    _, old, _ = small_en._read(model)
    lex.unpack(tmp_path, root)
    assert (graph / "words.txt").read_text() == WORDS + "kat 6\n"
    assert (model.parent / "words.txt").read_text() == WORDS + "kat 6\n"
    assert (graph / "phones/disambig.int").read_text() == "6\n7\n8\n9\n"
    _, data, addr = small_en._read(model)
    np.testing.assert_array_equal(data[: len(old)], old)
    assert addr[-1] == len(old)
    assert data[addr[-1]].view("f4") == -4.625
    assert struct.unpack_from("<IIfI", (graph / "G.fst").read_bytes(), 78 + 2 * 16) == (
        6,
        6,
        4.625,
        0,
    )
    with pytest.raises(ValueError, match="base vocabulary"):
        lex.unpack(tmp_path, root)


def test_word_pairs_bind_to_both_lexicon_and_quantized_lm(tmp_path, monkeypatch):
    seed = _fixture(tmp_path, monkeypatch)
    archive = tmp_path / "pairs.gz"
    with gzip.open(archive, "wt") as stream:
        stream.write("\\1-grams:\n-2 KAT\n-1 CAT\n\\2-grams:\n-0.5 CAT KAT\n\\3-grams:\n")
    compact = tmp_path / "packed"
    small_en.pack(seed, compact, coverage=True)
    graph = seed / "data/lang_books"
    lex.pack_pairs(archive, tmp_path, compact, graph / "words.txt", amount=1)
    root = tmp_path / "restored"
    shutil.copytree(graph, root / "data/lang_books")
    lm = small_en.unpack(compact, root, None) / "G.carpa"
    expected = lm.read_bytes()
    lm.write_bytes(expected + b"x")
    with pytest.raises(ValueError, match="Wrong context"):
        lex.unpack(tmp_path, root)
    lm.write_bytes(expected)
    lex.unpack(tmp_path, root)
    _, data, addr = small_en._read(lm)
    _, ids, logp, _ = small_en._children(data, addr[[2]])
    assert ids.tolist() == [2, 5, 6]
    assert logp.tolist() == [-2, -1, -1.25]


def test_refuse_unverified_dictionary_and_insufficient_vocabulary(tmp_path, monkeypatch):
    root = _fixture(tmp_path, monkeypatch)
    graph = root / "data/lang_books"
    source = tmp_path / "lex.txt"
    with pytest.raises(ValueError, match="Insufficient"):
        lex.pack(graph, tmp_path, source, tmp_path, extra=3)
    source.write_text("KAT K AE T\n")
    with pytest.raises(ValueError, match="checksum"):
        lex.pack(graph, tmp_path, source, tmp_path, extra=1)


def test_native_lexicon_has_both_homophones_with_distinct_phone_suffixes(tmp_path, monkeypatch):
    tool = kaldi_setup.BASE / "env/bin/fstprint"
    if not tool.exists():
        pytest.skip("OpenFst not installed")
    root = _fixture(tmp_path, monkeypatch)
    lex.unpack(tmp_path, root)
    text = subprocess.check_output([tool, root / "data/lang_books/L_disambig.fst"], text=True)
    arcs = [tuple(map(int, row.split()[:4])) for row in text.splitlines() if len(row.split()) > 1]
    # The two K AE T paths share acoustic symbols. Their suffixes alone differ.
    for word, suffix in ((2, 7), (6, 8)):
        state = next(b for a, b, p, w in arcs if (a, p, w) == (1, 3, word))
        for phone in (4, 5):
            state = next(b for a, b, p, w in arcs if (a, p, w) == (state, phone, 0))
        assert {b for a, b, p, w in arcs if (a, p, w) == (state, suffix, 0)} == {1, 2}


def test_decoder_applies_new_unigram_after_bos(tmp_path, monkeypatch):
    tool = kaldi_setup.BASE / "env/bin/lattice-lmrescore-const-arpa"
    if not tool.exists():
        pytest.skip("Kaldi not installed")
    root = _fixture(tmp_path, monkeypatch)
    lex.unpack(tmp_path, root)
    out = subprocess.run(
        [tool, "ark:-", root / "data/lang_fourgram/G.carpa", "ark,t:-"],
        text=True,
        input="utt \n0 1 6 0,0,1\n1 0,0,\n\n",
        check=True,
        capture_output=True,
    )
    # <s> backoff plus the new unigram, then </s>.
    assert float(out.stdout.splitlines()[1].split()[3].split(",")[0]) == 4.875
    assert float(out.stdout.splitlines()[2].split()[1].split(",")[0]) == 2
