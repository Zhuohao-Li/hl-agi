"""Check compact English lattice scoring and routing on synthetic words only."""

import gzip
import hashlib
import shutil
import struct
from pathlib import Path

import numpy as np
import pytest

from experiments.asr import kaldi_calibration as rank
from experiments.asr import kaldi_calibration_fit as fit
from experiments.asr import kaldi_score, kaldi_setup, small_en, small_lex
from experiments.asr.speech import edits

WORDS = {"<eps>": 0, "<unk>": 1, "a": 2, "the": 3, "#0": 4, "<s>": 5, "</s>": 6}
PHONES = {"<eps>": 0, "SIL": 1, "SPN_S": 2, "AH_S": 3, "DH_B": 4, "AH_E": 5, "#0": 6, "#1": 7}


def _carpa():
    # Explicit <s> a the with two lower-order backoffs for a missing </s>.
    states = bytearray()
    addresses = [0] * 7

    def add(i, p, b, arc=b""):
        if i:
            addresses[i] = 1 + len(states) // 4
        states.extend(struct.pack("<ffi", p, b, int(bool(arc))) + arc)

    add(1, -9, 0)
    add(2, -2, -0.75, struct.pack("<if", 3, -1.5))
    add(3, -3, 0)
    add(5, -4, 0, struct.pack("<ii", 2, 11))
    add(None, -0.5, -0.25, struct.pack("<if", 3, -0.125))
    add(6, -5, 0)
    return b"".join(
        (
            small_en._HEAD,
            small_en._INFO.pack(4, 5, 4, 6, 4, 1, 4, 4),
            small_en._STATES,
            struct.pack("<q", len(states) // 4),
            states,
            small_en._UNIGRAM,
            struct.pack("<i7q", 7, *addresses),
            small_en._END,
        )
    )


@pytest.fixture
def recipe(tmp_path):
    lang = tmp_path / "data/lang_books"
    lm = tmp_path / "data/lang_fourgram"
    lang.mkdir(parents=True)
    lm.mkdir(parents=True)
    (lm / "G.carpa").write_bytes(_carpa())
    for name, table in (("words", WORDS), ("phones", PHONES)):
        (lang / f"{name}.txt").write_text("".join(f"{w} {i}\n" for w, i in table.items()))
    lex = small_lex._lexicon(b"\x02\0\x03\0\x04\x05\x07", WORDS, PHONES)
    (lang / "L_disambig.fst").write_bytes(lex)
    return tmp_path


def _models(root):
    lang = root / "data/lang_books"
    words = kaldi_score._words(lang / "words.txt")
    return rank._lm(root / "data/lang_fourgram/G.carpa"), rank._lex(lang, words)


def test_lexicon_and_backoff(recipe):
    (bos, eos, prob), lex = _models(recipe)
    assert lex(2)[:5] == (1, 1, 1, True, True)
    assert lex(3)[:5] == (1, 2, 1, False, False)
    assert prob((bos, 2, 3)) == (-0.125, -3, -1.5, -0.125, 0.0)
    assert prob((bos, 2, eos)) == (-6.0, -5.0, -5.75, -6.0, -1.0)
    assert prob((bos, 4))[0] == -9.0
    with pytest.raises(ValueError, match="word ID"):
        prob((bos, 20))
    with pytest.raises(ValueError, match="pronunciation"):
        lex(6)


@pytest.mark.parametrize("ids", [(), (2,), (3, 2), (2, 3, 2, 3)])
def test_arc_sum_matches_training_features_including_eos(recipe, ids):
    lm, lex = _models(recipe)
    arcs = ["0 1 0 1,2,"]
    arcs.extend(f"{i} {i + 1} {w}" for i, w in enumerate(ids, 1))
    arcs.append(str(len(ids) + 1))
    rows = list(rank._calibrate(arcs, lm, lex))
    graph = ac = 0
    for row in rows:
        g, a, _ = row.split()[-1].split(",")
        graph += float(g)
        ac += float(a)
    features = fit._features(ids, 1.0, 2.0, lm, lex)
    expected = features[0] / 1.5 + sum(w * x for w, x in zip(rank.WEIGHTS, features, strict=True))
    assert graph / 1.5 + ac / 22.5 == pytest.approx(expected, abs=1e-7)


def test_lm_only_moves_the_graph_cost_once_and_preserves_acoustic_cost():
    seen = []

    def context(seq):
        seen.append(seq)
        return -7, -4, -6, -6.5, -2, -0.5

    arcs = ["0 1 0 2,3,", "1 2 7 5,6,", "2"]
    rows = list(rank._calibrate(arcs, (4, 8, context), None, lm_only=True))
    assert seen == [(4, 7), (4, 7, 8)]
    assert [row.split()[-1] for row in rows] == ["2,3,", "4.5,6,", "-0.5,0,"]


def test_read_nbest_checks_all_costs_and_ranks(tmp_path):
    for name, scores in (("hyp", "4 7"), ("graph", "1"), ("ac", "9")):
        (tmp_path / name).write_text(f"a-1 {scores}\n")
    assert fit._read_nbest(tmp_path) == {"a": [((4, 7), 1.0, 9.0)]}
    (tmp_path / "ac").write_text("a-1 2 3\n")
    with pytest.raises(ValueError, match="one graph"):
        fit._read_nbest(tmp_path)
    (tmp_path / "ac").write_text("a-2 9\n")
    with pytest.raises(ValueError, match="Mismatched"):
        fit._read_nbest(tmp_path)
    for name in ("hyp", "graph"):
        (tmp_path / name).write_text("a-2 5\n")
    with pytest.raises(ValueError, match="Missing N-best"):
        fit._read_nbest(tmp_path)


@pytest.mark.parametrize(
    "lines",
    [
        [],
        ["0 1 2"],
        ["1 2 3", "2"],
        ["0 1 2", "0 1 3", "1"],
        ["0 0 0", "0"],
        ["0 nan,0,"],
        ["0", "0"],
        ["0 1 2 0,1,2", "1"],
    ],
)
def test_missing_or_corrupt_arcs_fail(recipe, lines):
    with pytest.raises(ValueError):
        list(rank._calibrate(lines, *_models(recipe)))


def test_short_and_empty_boundaries():
    assert not rank._fast([], 0)
    assert not rank._fast([], 100)
    assert rank._fast(["I"], 25)
    assert not rank._fast(["I"], 26)
    assert rank._fast(["my", "day"], 50)


def test_identity_transform_retains_first_pass_without_accessing_sat(tmp_path, monkeypatch):
    monkeypatch.setattr(rank.kaldi_gate, "by_utterance", lambda *_: {"u": False})
    assert rank.rerank(tmp_path, "part", {"u": []}) == {"u": []}
    with pytest.raises(ValueError, match="Posterior capture"):
        rank.rerank(tmp_path, "part", {"u": []}, capture={})
    with pytest.raises(ValueError, match="every gated"):
        rank.rerank(tmp_path, "part", {})


@pytest.mark.parametrize("fast", [False, True])
def test_mix_only_fast_adapted_utterances(recipe, monkeypatch, fast):
    active = {"first": False, "short": True, "slow": True, "empty": True}
    frames = {"first": 10, "short": 25, "slow": 26, "empty": 0}
    baseline = {k: ["old"] for k in active}
    monkeypatch.setattr(rank.kaldi_gate, "by_utterance", lambda *_: active)
    capture = {}
    with pytest.raises(ValueError, match="Posterior capture"):
        rank.rerank(recipe, "part", baseline, fast=fast, capture=capture)
    assert capture == {}
    calls = []

    def prepare(root, split, work, lm, lex, *, first_pass=False, subset=None):
        keys = sorted(active if subset is None else subset)
        calls.append(keys)
        index = work / ("si.scp" if first_pass else "sat.scp")
        index.write_text("".join(f"{k} file:0\n" for k in keys))
        return index, {k.encode() for k in keys}, {} if first_pass else frames

    def decode(root, work, inputs, weights, words):
        if len(inputs) == 1:
            return {k: [] if k == "empty" else ["a"] for k in active}
        assert inputs[0][1] == inputs[1][1] == {b"short"}
        assert weights == [0.8, 0.2]
        return {"short": ["the"]}

    monkeypatch.setattr(rank, "_prepare", prepare)
    monkeypatch.setattr(rank.kaldi_fusion, "_decode_scaled", decode)
    pred = rank.rerank(recipe, "part", baseline, fast=fast)
    assert pred == {
        "first": ["old"],
        "short": ["the"] if fast else ["a"],
        "slow": ["a"],
        "empty": [],
    }
    assert calls == [sorted(active)] + ([["short"]] if fast else [])
    assert all(row == ["old"] for row in baseline.values())


def test_missing_lattice_is_not_silently_accepted(recipe, monkeypatch):
    monkeypatch.setattr(rank.kaldi_gate, "by_utterance", lambda *_: {"u": True})
    monkeypatch.setattr(rank, "_prepare", lambda *_: ("sat", set(), {}))
    with pytest.raises(ValueError, match="Unmatched SAT"):
        rank.rerank(recipe, "part", {"u": ["old"]})


def test_fit_only_captures_decisions_that_reached_the_reranker(recipe, monkeypatch):
    from experiments.asr.kaldi_syntax import encode

    table = encode(
        recipe / "data/lang_books/words.txt",
        np.arange(7),
        np.zeros(7),
        np.zeros((7, 7)),
        np.zeros((7, 7, 7)),
    )
    (recipe / "data/lang_fourgram/syntax.bin").write_bytes(table)
    monkeypatch.setattr(rank.kaldi_gate, "by_utterance", lambda *_: {"u": True, "v": False})
    monkeypatch.setattr(rank, "_prepare", lambda *_: ("sat", {b"u", b"v"}, {"u": 100, "v": 30}))

    def decode(*args, posteriors):
        posteriors.write_text("u [ 2 1 ]\nv [ 2 1 ]\n")
        return {"u": ["a"], "v": ["a"]}

    monkeypatch.setattr(rank.kaldi_fusion, "_decode_scaled", decode)
    old = {"u": ["old"], "v": ["fallback"]}
    subset = {}
    with pytest.raises(ValueError, match="one empty"):
        rank.rerank(recipe, "part", old, capture={}, capture_active=subset)
    result = rank.rerank(recipe, "part", old, fast=False, capture_active=subset)
    assert result == {"u": ["a"], "v": ["fallback"]}
    assert set(subset) == {"u"}
    with pytest.raises(ValueError, match="one empty"):
        rank.rerank(recipe, "part", old, capture_active=subset)


def test_edit_distance_extends_past_machine_word():
    long = tuple(range(95))
    for seq in ((), (2,), long, long[1:] + (2,)):
        for other in ((), (3,), long[2:]):
            assert fit._distances(seq)(other) == edits(seq, other)


@pytest.mark.parametrize("syntax", [False, True, "margin"])
def test_native_pipeline_without_labels_then_offline_fit(recipe, monkeypatch, syntax):
    local = kaldi_setup.BASE / "env/bin"
    if (local / "lattice-expand-ngram").is_file():
        monkeypatch.setenv("PATH", str(local), prepend=":")
    if not shutil.which("lattice-expand-ngram"):
        pytest.skip("Requires local Kaldi")
    (recipe / "path.sh").write_text("export LC_ALL=C\n")
    if syntax:
        from experiments.asr.kaldi_syntax import encode

        table = encode(
            recipe / "data/lang_books/words.txt",
            np.arange(7),
            np.full(7, -15.0),
            np.zeros((7, 7)),
            np.zeros((7, 7, 7)),
        )
        (recipe / "data/lang_fourgram/syntax.bin").write_bytes(table)
        if syntax == "margin":
            from experiments.asr import kaldi_margin

            (recipe / "data/lang_fourgram/margin.bin").write_bytes(
                kaldi_margin.MAGIC + bytes(8 * kaldi_margin.WIDTH)
            )
    monkeypatch.setattr(rank.kaldi_gate, "by_utterance", lambda *_: {"u": True})
    sat = recipe / "exp/sat/decode_fourgram_tiny"
    sat.mkdir(parents=True)
    (sat / "num_jobs").write_text("1\n")
    (sat / "lat.1.gz").write_bytes(gzip.compress(b"u \n0 1 2 0,0,1_2\n0 1 3 8,1,1_2\n1 0,0,\n\n"))

    def first_pass(root, split, *, fourgram, first_pass):
        assert fourgram and first_pass
        si = Path(str(sat) + ".si")
        si.mkdir()
        (si / "num_jobs").write_text("1\n")
        (si / "lat.1.gz").write_bytes(gzip.compress(b"u \n0 1 3 0,0,1_2\n1 0,0,\n\n"))

    monkeypatch.setattr(rank.kaldi_full, "rescore", first_pass)
    assert rank.rerank(recipe, "tiny", {"u": ["old"]}) == {"u": ["a"]}
    data = recipe / "labels"
    data.mkdir()
    (data / "text").write_text("u the\n")
    (data / "id_map.tsv").write_text("u tiny-1\n")
    inputs = [(recipe, "tiny", data)]
    weights = fit.fit(inputs)
    assert len(weights) == 18 and np.isfinite(weights).all()
    with pytest.raises(ValueError, match="repeated"):
        fit.fit(inputs + inputs)


def test_calibration_command_accepts_only_all_practice_labels(tmp_path, monkeypatch):
    from experiments.asr import kaldi_clean_dev

    monkeypatch.setattr(
        kaldi_clean_dev, "practice_groups", lambda: {"first": ["two"], "second": ["one"]}
    )
    digest = hashlib.sha256(b"one\ta\ntwo\tthe\n").hexdigest()
    monkeypatch.setitem(kaldi_clean_dev.LABELS, "practice", digest)
    args = []
    for split, key, word in (("first", "two", "the"), ("second", "one", "a")):
        data = tmp_path / "data" / split
        data.mkdir(parents=True)
        (data / "text").write_text(f"u {word}\n")
        (data / "id_map.tsv").write_text(f"u {key}\n")
        (data / "utt2spk").write_text("u spk\n")
        args += ["--input", str(tmp_path), split, str(data)]
    calls = []

    def gate(root, split):
        calls.append(split)
        return {"u": False}

    monkeypatch.setattr(fit.kaldi_gate, "by_utterance", gate)
    with pytest.raises(ValueError, match="practice"):
        fit.main(args[:4])
    (data / "text").write_text("u the\n")
    with pytest.raises(ValueError, match="practice"):
        fit.main(args)
    (data / "text").write_text("u a\n")
    (data / "id_map.tsv").write_text("u other\n")
    with pytest.raises(ValueError, match="practice"):
        fit.main(args)
    assert not calls
    (data / "id_map.tsv").write_text("u one\n")
    with pytest.raises(ValueError, match="No distinct"):
        fit.main(args)
    assert calls == ["first", "second"]


def test_no_pooled_adaptation_for_calibration_command(tmp_path, monkeypatch):
    from experiments.asr import kaldi_clean_dev

    data = tmp_path / "data" / "merged"
    data.mkdir(parents=True)
    (data / "text").write_text("u a\nv the\n")
    (data / "id_map.tsv").write_text("u one\nv two\n")
    (data / "utt2spk").write_text("u spk\nv spk\n")
    digest = hashlib.sha256(b"one\ta\ntwo\tthe\n").hexdigest()
    monkeypatch.setitem(kaldi_clean_dev.LABELS, "practice", digest)
    ids = hashlib.sha256(b"one\ntwo\n").hexdigest()
    monkeypatch.setitem(kaldi_clean_dev.SPLITS, "practice", (2, 2, ids))
    monkeypatch.setattr(fit.kaldi_gate, "by_utterance", lambda *_: {"u": False, "v": False})
    with pytest.raises(ValueError, match="independent"):
        fit.main(["--input", str(tmp_path), "merged", str(data)])


@pytest.mark.parametrize("split", ["practice", "confirm"])
def test_cannot_swap_calibration_labels_and_ids_together(tmp_path, monkeypatch, split):
    from experiments.asr import kaldi_clean_dev

    data = tmp_path / "data" / split
    data.mkdir(parents=True)
    (data / "text").write_text("u the\nv a\n")
    (data / "id_map.tsv").write_text("v one\nu two\n")
    (data / "utt2spk").write_text("u s1\nv s2\n")
    digest = hashlib.sha256(b"one\ta\ntwo\tthe\n").hexdigest()
    ids = hashlib.sha256(b"one\ntwo\n").hexdigest()
    monkeypatch.setitem(kaldi_clean_dev.LABELS, "practice", digest)
    monkeypatch.setitem(kaldi_clean_dev.SPLITS, "practice", (2, 2, ids))
    monkeypatch.setattr(kaldi_clean_dev, "practice_groups", lambda: {"confirm": ["one", "two"]})
    monkeypatch.setattr(fit.kaldi_gate, "by_utterance", lambda *_: pytest.fail("Used wrong labels"))
    with pytest.raises(ValueError, match="practice"):
        fit.main(["--input", str(tmp_path), split, str(data)])
