"""Synthetic English class, neighbor and lattice calibration checks."""

import hashlib
import lzma
import struct

import numpy as np
import pytest

from experiments.asr import kaldi_calibration as rank
from experiments.asr import kaldi_syntax, kaldi_tiny, kaldi_tiny_fit
from experiments.asr import kaldi_tiny_calibration_fit as arc_fit


@pytest.fixture(scope="module")
def payloads(tmp_path_factory):
    words = tmp_path_factory.mktemp("labels") / "words.txt"
    words.write_text("<eps> 0\n<s> 1\n</s> 2\n<unk> 3\na 4\nbook 5\nhere 6\n")
    digest = hashlib.sha256(words.read_bytes()).digest()
    n, k = 7, 160
    header = struct.pack("<4s32sIBBBB", b"TC01", digest, n, k, 2, 4, 3)
    group = bytes([0, 0, 1, 3, 4, 5, 6])
    prior = np.zeros(n, "i1")
    prior[5] = -32
    pair = np.zeros((k, k), "i1")
    pair[4, 5] = 4
    tri = np.zeros((k, k, k), "i1")
    tri[0, 4, 5] = -1
    grammar = header + lzma.compress(
        group + prior.tobytes() + pair.tobytes() + tri.tobytes(), preset=0
    )
    # For "a book", each word contributes its preference for the other's class.
    sides = np.zeros((2, 2, k), "i1")
    sides[0, 1, 4] = 3
    sides[1, 0, 5] = -1
    neighbors = lzma.compress(struct.pack("<II", 4, 5) + sides.tobytes())
    return grammar, neighbors, words


@pytest.fixture(scope="module")
def model(payloads):
    return kaldi_tiny.Tiny(*payloads)


@pytest.mark.parametrize(
    "lp,bigram,weight",
    [(-11, -10.5, 0.75), (-11, -10, 0.75), (-9, -8, 0.15), (-7, -8, 0.0375)],
)
def test_backoff_depth_and_two_neighbor_contributions(model, lp, bigram, weight):
    # A tie of unigram and bigram goes to the shorter level.
    raw = (lp, -10, bigram, -8.5, -1)
    bos, eos, score = model.wrap((1, 2, lambda seq: raw))
    assert (bos, eos) == (1, 2)
    for seq, cls in [((4, 5), -7), ((1, 4, 5), -7.5)]:
        expected = 0.9 * (lp + weight * (cls - lp - 0.5) + (3 - 1) / 8)
        assert score(seq) == pytest.approx((expected, *raw[1:], lp - expected))
    # Neither neighbor is listed. The fallback must not index a different row.
    assert score((6, 3))[0] == pytest.approx(0.9 * (lp + weight * (-lp - 0.5)))


def test_calibration_charges_new_cost_once_and_preserves_epsilon(model, monkeypatch):
    raw = (-11, -10, -10.5, -11, -1)
    lm = model.wrap((1, 2, lambda seq: raw))
    # Only the joint coefficient is enabled. Its input is graph + lp,
    # so replacing an LM cost preserves the non-language component exactly.
    monkeypatch.setattr(rank, "WEIGHTS", (0.0, 0.2) + (0.0,) * 15)
    arcs = ["0 1 0 3,1,", "1 2 4 12,2,", "2 3 5 13,3,", "3 14,4,"]
    rows = list(rank._calibrate(arcs, lm, lambda _: (0.0,) * 10))
    costs = [tuple(map(float, row.split()[-1].split(",")[:2])) for row in rows]
    assert costs[0] == pytest.approx((3 * 1.3, 1))
    for i, seq in enumerate([(1, 4), (1, 4, 5), (1, 4, 5, 2)], 1):
        lp = lm[2](seq)[0]
        assert costs[i] == pytest.approx((1.3 * i - lp, i + 1))


def test_mismatched_labels_and_duplicate_neighbor_ids_fail(payloads, tmp_path):
    grammar, neighbors, words = payloads
    wrong = tmp_path / "other"
    wrong.write_text("a 1\n")
    with pytest.raises(ValueError):
        kaldi_tiny.Tiny(grammar, neighbors, wrong)
    duplicate = lzma.compress(struct.pack("<II", 4, 4) + lzma.decompress(neighbors)[8:])
    with pytest.raises(ValueError):
        kaldi_tiny.Tiny(grammar, duplicate, words)


@pytest.mark.parametrize(
    "tiny,syntax", [(False, False), (True, False), (False, True), (True, True)]
)
def test_arc_and_posterior_modes_are_independent(payloads, tmp_path, monkeypatch, tiny, syntax):
    grammar, neighbors, words = payloads
    lang = tmp_path / "data/lang_books"
    path = tmp_path / "data/lang_fourgram"
    lang.mkdir(parents=True)
    path.mkdir(parents=True)
    labels = lang / "words.txt"
    labels.write_bytes(words.read_bytes())
    if tiny:
        (path / "tri.bin").write_bytes(grammar)
        (path / "special.bin").write_bytes(neighbors)
    if syntax:
        classes = np.array([0, 0, 1, 2, 2, 2, 2])
        syntax_data = kaldi_syntax.encode(
            labels, classes, np.zeros(7), np.zeros((3, 3)), np.zeros((3, 3, 3))
        )
        (path / "syntax.bin").write_bytes(syntax_data)
        digest = hashlib.sha256(words.read_bytes()).digest()
        (path / "topic.bin").write_bytes(b"LSA1" + digest + lzma.compress(bytes(7 * 16)))

    def prepare(root, split, work, lm, lex):
        assert len(lm[2]((4, 5))) == (6 if tiny else 5)
        return work / "sat.scp", {b"u"}, {"u": 100}

    def decode(root, work, inputs, weights, words, *, posteriors=None):
        assert (posteriors is not None) == syntax
        if posteriors is not None:
            posteriors.write_text("u [ 4 1 ] [ 5 1 ]\n")
        return {"u": ["a", "book"]}

    original = kaldi_syntax.Syntax.rerank

    def check(self, *args, **kwargs):
        # The posterior grammar must retain the raw LM, not the arc adjustment.
        assert len(self.context((4, 5))) == 5
        assert self.vectors is not None
        return original(self, *args, **kwargs)

    monkeypatch.setattr(rank.kaldi_gate, "by_utterance", lambda *_: {"u": True})
    monkeypatch.setattr(rank, "_lm", lambda *_: (1, 2, lambda seq: (-11, -10, -10.5, -11, -1)))
    monkeypatch.setattr(rank, "_lex", lambda *_: None)
    monkeypatch.setattr(rank, "_prepare", prepare)
    monkeypatch.setattr(rank.kaldi_fusion, "_decode_scaled", decode)
    monkeypatch.setattr(kaldi_syntax.Syntax, "rerank", check)
    assert rank.rerank(tmp_path, "dev", {"u": []}, fast=False) == {"u": ["a", "book"]}


def test_sentence_breaks_and_uneven_counter_blocks(tmp_path):
    # The same pairs and triples must survive any split, including a
    # one-token block and an unknown token that occupies a real word slot.
    tokens = tmp_path / "tokens"
    np.array([4, 3, 5, 0, 6, 4, 0, 5, 0], "i4").tofile(tokens)
    for block in (1, 3, 16):
        pairs, tri, left, right = kaldi_tiny_fit._counts(tokens, np.arange(7), np.arange(7), block)
        assert pairs.sum() == left.sum() == right.sum() == 3
        assert tri.sum() == tri[4, 3, 5] == 1
        assert left[4, 6] == right[6, 4] == 1
        assert pairs[5, 6] == pairs[4, 5] == 0


def test_topic_can_contribute_distant_evidence_when_class_terms_tie(payloads):
    # Hold every local language score fixed. Only the topic pair two positions
    # apart should be strong enough to reverse this small posterior margin.
    words = payloads[2]
    classes = np.array([0, 0, 1, 2, 2, 2, 2])
    syntax = kaldi_syntax.encode(words, classes, np.zeros(7), np.zeros((3, 3)), np.zeros((3, 3, 3)))
    lm = (1, 2, lambda _: (-4.0,) * 5)
    vectors = np.zeros((7, 16), "i1")
    vectors[5, 0] = vectors[6, 0] = 64
    topic = b"LSA1" + hashlib.sha256(words.read_bytes()).digest() + lzma.compress(vectors.tobytes())
    plain = kaldi_syntax.Syntax(syntax, words, lm)
    shared = kaldi_syntax.Syntax(syntax, words, lm, topic=topic)
    bins = [[(4, 0.52), (5, 0.48)], [(3, 1.0)], [(6, 1.0)]]
    assert plain.apply(bins) == [4, 3, 6]
    assert shared.apply(bins) == [5, 3, 6]
    assert shared.apply([bins[0], bins[2]]) == [4, 6]


def test_build_class_fallback_without_shipping_original_syntax(tmp_path, monkeypatch):
    from experiments.asr import english_text, kaldi_syntax_fit, small_bundle, small_lex

    graph = tmp_path / "graph"
    graph.mkdir()
    source = tmp_path / "corpus.gz"
    monkeypatch.setattr(small_lex, "_extension", lambda *args: ({"word": 0},))
    monkeypatch.setattr(english_text, "sentences", lambda: ["word"])
    monkeypatch.setattr(kaldi_syntax_fit, "build", lambda *a, **kw: b"full")

    def fallback(path, words, syntax, *, temp_dir, common, topic, tuned):
        assert common == topic == tuned
        assert path == source and syntax == b"full"
        assert words.read_text() == "word 0\n"
        if topic:
            return b"trigram", b"neighbor", b"distant"
        return b"trigram", b"neighbor"

    monkeypatch.setattr(kaldi_tiny_fit, "build", fallback)
    with pytest.raises(ValueError, match="--english-class-lm"):
        small_bundle.build(tmp_path / "bad.pyz", 1, english_common=True)
    with pytest.raises(ValueError, match="--english-class-lm"):
        small_bundle.build(tmp_path / "bad.pyz", 1, english_class_topic=True)
    with pytest.raises(ValueError, match="--english-common"):
        small_bundle.build(tmp_path / "bad.pyz", 1, english_arc_fit=True)
    small_bundle._pack_syntax(graph, tmp_path / "labels", class_lm=source)
    assert {p.name: p.read_bytes() for p in graph.iterdir()} == {
        "tri.bin": b"trigram",
        "special.bin": b"neighbor",
    }
    small_bundle._pack_syntax(
        graph, tmp_path / "labels", class_lm=source, common=True, class_topic=True, tuned=True
    )
    assert (graph / "topic.bin").read_bytes() == b"distant"
    with pytest.raises(ValueError, match="--calibrate-en"):
        small_bundle.build(tmp_path / "bad.pyz", 1, english_class_lm=source)
    with pytest.raises(ValueError, match="--english-syntax"):
        small_bundle.build(
            tmp_path / "bad.pyz",
            1,
            english_class_lm=source,
            english_syntax=True,
            calibration="single",
        )


def test_neighbor_table_is_bound_to_the_exact_class_grammar(payloads):
    grammar, neighbors, words = payloads
    current = b"TC02" + grammar[4:]
    bound = hashlib.sha256(current).digest() + neighbors
    kaldi_tiny.Tiny(current, bound, words)
    for wrong in (neighbors, hashlib.sha256(grammar).digest() + neighbors):
        with pytest.raises(ValueError, match="Mismatched"):
            kaldi_tiny.Tiny(current, wrong, words)
    assert np.array_equal(kaldi_tiny_fit._top(np.array([2, 4, 2, 2, 3]), 3), [1, 4, 0])


def test_restore_backoff_only_for_unseen_pairs_of_frequent_words(payloads, model):
    grammar, neighbors, words = payloads
    pos = struct.calcsize("<4s32sIBBB")
    header = b"TC02" + grammar[4:pos] + b"\x07" + grammar[pos + 1 :]
    tied = hashlib.sha256(header).digest() + neighbors
    enabled = kaldi_tiny.Tiny(header, tied, words)
    for seq, lp, change in [
        ((4, 5), -11, -0.125),
        ((4, 5), -9, 0),
        ((4, 6), -11, 0),
        ((6, 5), -11, 0),
    ]:
        ctx = (1, 2, lambda _, lp=lp: (lp, -10, -8, -9, -1))
        old, new = (m.wrap(ctx)[2](seq) for m in (model, enabled))
        assert new[0] == pytest.approx(old[0] + change)
        assert new[1:5] == old[1:5]
        assert new[5] == pytest.approx(old[5] - change)


def test_sparse_costs_keep_scores_and_bind_neighbors(payloads, model):
    grammar, neighbors, words = payloads
    header = b"TC03" + grammar[4:44]
    raw = lzma.decompress(grammar[44:])
    dense = raw[: -(160**3)]
    mask = kaldi_tiny_fit._sparse(raw[-(160**3) :])
    stream = header + lzma.compress(dense + mask)
    bound = hashlib.sha256(stream).digest() + neighbors
    sparse = kaldi_tiny.Tiny(stream, bound, words)
    for attr in ("group", "unigram", "pair", "triple", "left", "right", "rank"):
        assert np.array_equal(getattr(sparse, attr), getattr(model, attr))
    assert sparse.binding == bound[:32]
    with pytest.raises(ValueError, match="Mismatched"):
        kaldi_tiny.Tiny(stream, hashlib.sha256(grammar).digest() + neighbors, words)
    for bad in (mask[:-1], mask[:-1] + b"\0", mask + b"x"):
        with pytest.raises(ValueError, match="class mask"):
            kaldi_tiny.Tiny(header + lzma.compress(dense + bad), bound, words)


@pytest.mark.parametrize("magic", [b"TC02", b"TC03"])
def test_tuned_tiny_arcs_need_bound_tables_and_an_explicit_flag(payloads, magic):
    grammar, neighbors, words = payloads
    raw = lzma.decompress(grammar[44:])
    if magic == b"TC03":
        raw = raw[: -(160**3)] + kaldi_tiny_fit._sparse(raw[-(160**3) :])

    def payload(flag):
        return magic + grammar[4:43] + bytes((flag,)) + lzma.compress(raw, preset=0)

    plain, adjusted = payload(7), payload(15)
    old = kaldi_tiny.Tiny(plain, hashlib.sha256(plain).digest() + neighbors, words)
    new = kaldi_tiny.Tiny(adjusted, hashlib.sha256(adjusted).digest() + neighbors, words)
    assert old.common and new.common and not old.tuned and new.tuned
    with pytest.raises(ValueError, match="Mismatched"):
        kaldi_tiny.Tiny(adjusted, hashlib.sha256(plain).digest() + neighbors, words)
    with pytest.raises(ValueError, match="Wrong English"):
        kaldi_tiny.Tiny(payload(11), neighbors, words)
    # Include a guaranteed trigram residual and the common-pair backoff case.
    for lp in (-11, -9, -8):
        lm = (1, 2, lambda seq, lp=lp: (lp, -10, -8, -8.5, -1))
        before, after = (m.wrap(lm)[2]((1, 4, 5)) for m in (old, new))
        weight = 0.841 if lp == -11 else 0.243 if lp == -9 else 0.119
        expected = 0.9 * (lp + weight * (-7.5 - lp - 0.5))
        expected += 1.47 * 2 / 8 - 0.205 * 0.5
        if lp == -11:
            expected += 0.311 - 0.159 - 0.096
        assert before[0] != after[0]
        assert after == pytest.approx((expected, *before[1:5], lp - expected))
    # An unlisted target gets only the general one-word backoff adjustment.
    lm = (1, 2, lambda seq: (-11, -10, -8, -8.5, -1))
    score = new.wrap(lm)[2]((4, 6))[0]
    assert score == pytest.approx(0.9 * (-11 + 0.841 * 10.5) - 0.096)


def test_train_and_inference_costs_match_for_an_entire_path(payloads, monkeypatch):
    grammar, neighbors, words = payloads
    grammar = b"TC02" + grammar[4:43] + b"\x07" + grammar[44:]
    tiny = kaldi_tiny.Tiny(grammar, hashlib.sha256(grammar).digest() + neighbors, words)

    def context(seq):
        return ({4: -9, 5: -11, 2: -7}[seq[-1]], -10, -8, -8.5, -1)

    def lex(word):
        return (word, *([0] * 9))

    raw = 1, 2, context
    lm = tiny.wrap(raw)
    paths = ["0 1 4 5,8,", "1 2 5 4,2,", "2 1,0,"]

    def costs(rows):
        return np.sum([list(map(float, r.split()[-1].split(",")[:2])) for r in rows], axis=0)

    graph, acoustic = costs(rank._calibrate(paths, lm, None, lm_only=True))
    features = arc_fit._features(tiny, raw, lex)((4, 5), graph, acoustic)
    # Include the end of the sentence and exactly one missing common-word pair.
    assert features[4:] == pytest.approx([0.25, 1, 1, -1, -0.5])
    g, a = costs(rank._calibrate(paths, lm, lex))
    assert features[0] == pytest.approx((g + a / 15) / 1.5)
    monkeypatch.setattr(tiny, "tuned", True)
    g, a = costs(rank._calibrate(paths, tiny.wrap(raw), lex))
    delta = np.array([0.841, 0.243, 0.119, 1.47, -0.096, 0.311, 0.159, 0.205])
    delta -= [0.75, 0.15, 0.0375, 0.9, 0, 0, 0.125, 0]
    delta[:3] /= [0.75, 0.15, 0.0375]
    factor = rank.WEIGHTS[2] - rank.WEIGHTS[0] - 2 / 3
    assert features[0] + factor * (features[1:] @ delta) == pytest.approx((g + a / 15) / 1.5)
