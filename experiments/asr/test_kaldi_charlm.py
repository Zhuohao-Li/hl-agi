"""Tiny synthetic texts and fake Kaldi programs. No corpus access."""

import gzip
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from experiments.asr import kaldi_charlm as lm

WORDS = ["<eps>", "<unk>", "甲", "乙", "丙", "丁", "#0", "<s>", "</s>"]
VOCAB = {w: i for i, w in enumerate(WORDS)}
ROWS = ["甲乙甲乙", "丙乙甲乙", "丁乙甲乙", "戊乙甲乙", "甲乙甲乙"]


def test_modified_kn_and_normalized_backoff():
    counts = np.repeat([1, 2, 3, 4], [8, 4, 2, 1])
    np.testing.assert_allclose(lm._discount(counts)[[0, 8, 12, 14]], [0.5, 1.25, 2, 2])
    tables = lm._counts(ROWS, VOCAB)
    unigrams = dict(zip(*tables[0], strict=True))
    assert unigrams[VOCAB["乙"]] == 4  # distinct predecessors, including <unk>
    assert unigrams[VOCAB["<s>"]] == 0
    pairs = dict(zip(*tables[1], strict=True))
    assert pairs[VOCAB["<s>"] * len(VOCAB) + VOCAB["甲"]] == 2
    assert VOCAB["</s>"] * len(VOCAB) + VOCAB["<s>"] not in pairs

    probs, backoff = {}, {}
    for n, (keys, p, b) in enumerate(lm._levels(tables, VOCAB), 1):
        for i, key in enumerate(map(int, keys)):
            gram = tuple(key // len(VOCAB) ** j % len(VOCAB) for j in reversed(range(n)))
            probs[gram] = p[i]
            if b is not None and gram[-1] != VOCAB["</s>"]:
                backoff[gram] = b[i]

    def probability(gram):
        if gram in probs:
            return probs[gram]
        return backoff[gram[:-1]] * probability(gram[1:])

    for history in [(), *backoff]:
        assert sum(probability((*history, w)) for w in unigrams) == pytest.approx(1.0)


@pytest.fixture
def compiled(tmp_path, monkeypatch):
    for name in (lm.WORDS, f"{lm.OLD}/words.txt"):
        path = tmp_path / name
        path.parent.mkdir(parents=True)
        path.write_text("".join(f"{w} {i}\n" for w, i in VOCAB.items()))
    (tmp_path / lm.OLD / "G.fst").write_bytes(b"old")
    monkeypatch.setattr(lm.kaldi_news, "SOURCES", {})
    monkeypatch.setattr(lm.kaldi_news, "_corpus", lambda folder: ROWS)

    def run(root, command, *args, **kwargs):
        if command.startswith("arpa-to-const-arpa"):
            arpa = args[-2].read_text()
            assert f"ngram {lm.ORDER}=" in arpa and arpa.endswith("\\end\\\n")
            args[-1].write_bytes(b"compiled")
        elif command.startswith("fstproject"):
            args[-1].write_bytes(b"projected")
        elif command.startswith("lattice-lmrescore"):
            assert kwargs["stdin"].read() == b"AB"
            assert "--lm-scale=-1" in command and "--lm-scale=1" in command
            Path(args[-1].removeprefix("ark:")).write_bytes(b"new")
        else:
            assert "lattice-mbr-decode" in command
            Path(args[-1].removeprefix("ark,t:")).write_text("a 2 3\nb 1\n")

    monkeypatch.setattr(lm.kaldi_fusion, "_run", run)
    cache = tmp_path / "model"
    lm.build(tmp_path, cache)
    monkeypatch.setattr(lm.kaldi_news, "_corpus", lambda folder: pytest.fail("unexpected rebuild"))
    return tmp_path, cache


def test_reuse_checks_model_and_graph(compiled, monkeypatch):
    root, cache = compiled
    model = lm.build(root, cache)
    with monkeypatch.context() as patch:
        patch.setattr(lm, "ORDER", 3)
        with pytest.raises(ValueError, match="Mismatched"):
            lm.build(root, cache)
    model.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Mismatched"):
        lm.build(root, cache)
    model.write_bytes(b"compiled")
    (root / lm.OLD / "G.fst").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Mismatched"):
        lm.build(root, cache)
    (root / lm.WORDS).write_text("甲 1\n")
    with pytest.raises(ValueError, match="vocabularies"):
        lm.build(root, cache)


def test_replace_and_decode_arbitrary_direct_directory(compiled):
    root, cache = compiled
    src = root / "diag"
    src.mkdir()
    (src / "num_jobs").write_text("2\n")
    for i, content in [(1, b"A"), (2, b"B")]:
        (src / f"lat.{i}.gz").write_bytes(gzip.compress(content))
    archive = lm.rescore(root, src, root / "result.ark", cache)
    assert lm.decode(root, archive) == {"a": ["甲", "乙"], "b": ["<unk>"]}
    with pytest.raises(FileExistsError):
        lm.rescore(root, src, archive, cache)
    (src / "num_jobs").write_text("1")
    with pytest.raises(ValueError, match="shards"):
        lm.rescore(root, src, root / "other.ark", cache)
    (src / "words.txt").write_text("错误 1\n")
    with pytest.raises(ValueError, match="vocabulary"):
        lm.rescore(root, src, root / "other.ark", cache)
    assert gzip.decompress((src / "lat.1.gz").read_bytes()) == b"A"


def test_select_actual_pass_and_validate_keys(tmp_path, monkeypatch):
    mapping = {"a": True, "b": False}
    monkeypatch.setattr(lm.kaldi_gate, "by_utterance", lambda root, split: mapping)
    monkeypatch.setattr(lm, "rescore", lambda root, directory, output, cache: directory)

    def decode(root, archive):
        return {key: [archive.name] for key in ["a", "b"]}

    monkeypatch.setattr(lm, "decode", decode)
    assert lm.predict(tmp_path, "demo") == {
        "a": ["decode_direct_demo"],
        "b": ["decode_direct_demo.si"],
    }
    mapping["c"] = False
    with pytest.raises(ValueError, match="utterance map"):
        lm.predict(tmp_path, "demo")


def test_blend_aligns_independent_passes_and_shares_checked_model(compiled, monkeypatch):
    primary, cache = compiled
    second = primary / "second"
    for folder in ("data", "exp"):
        shutil.copytree(primary / folder, second / folder)
    for root in (primary, second):
        for suffix in ("", ".si"):
            shards = root / f"exp/sat/decode_direct_demo{suffix}"
            shards.mkdir()
            (shards / "num_jobs").write_text("1")
            (shards / "lat.1.gz").write_bytes(gzip.compress(b"AB"))
    active = {primary: {"a": True, "b": False}, second: {"a": False, "b": True}}
    monkeypatch.setattr(lm.kaldi_gate, "by_utterance", lambda root, split: active[root])
    original = lm.kaldi_fusion._run

    def run(root, command, *args, **kwargs):
        if command.startswith("lattice-scale"):
            assert list(map(float, args[:2])) == [1 / 27, 1 / 1.5]
            mode = "si" if args[2].endswith(".si.ark") else "sat"
            Path(args[3].split(",")[-1]).write_text(f"b {mode}\na {mode}\n")
        elif "lattice-combine" in command:
            weights, log, left, right = args
            assert list(map(float, weights.split(":"))) == [1 / 3, 2 / 3]
            assert Path(left.removeprefix("scp:")).read_text() == "a si\nb sat\n"
            assert Path(right.removeprefix("scp:")).read_text() == "a sat\nb si\n"
            Path(log).write_text(
                "Processed 2 utterances: with a total of 4 lattices across 2 different systems\n"
                "Produced output for 2 utterances; 0 total missing lattices and 0 total lattices had errors\n"
            )
            return SimpleNamespace(stdout=b"b 1\na 2 3\n")
        else:
            return original(root, command, *args, **kwargs)

    monkeypatch.setattr(lm.kaldi_fusion, "_run", run)
    assert lm.blend(primary, second, "demo", cache) == {"a": ["甲", "乙"], "b": ["<unk>"]}
    with monkeypatch.context() as patch:
        patch.setattr(lm.mandarin_text, "SHA256", "other corpus")
        with pytest.raises(ValueError, match="Mismatched"):
            lm.blend(primary, second, "demo", cache)
    active[second]["extra"] = False
    with pytest.raises(ValueError, match="utterance map"):
        lm.blend(primary, second, "demo", cache)
    (second / lm.WORDS).write_text("乙 2\n")
    with pytest.raises(ValueError, match="different vocabularies"):
        lm.blend(primary, second, "demo", cache)


def test_speaker_basis_has_its_own_default_scale(compiled, monkeypatch):
    root, _ = compiled
    original = lm.kaldi_fusion._run
    scales = []

    def run(root, command, *args, **kwargs):
        scales.append(float(args[0]))
        return original(root, command, *args, **kwargs)

    monkeypatch.setattr(lm.kaldi_fusion, "_run", run)
    lm.decode(root, root / "characters.ark")
    (root / "exp/sat/graph_direct/basis.mat").touch()
    lm.decode(root, root / "characters.ark")
    lm.decode(root, root / "characters.ark", lmwt=20)
    assert scales == [1 / 27, 1 / 22.5, 1 / 30]
