"""Calibrate compact English four-gram lattice costs, then decode by minimum risk.

Each arc needs a unique three-word history. The local lexical and backoff
terms come from the same restored graph as the first pass. Keep unadapted
utterances on the original first-pass route.
"""

import math
import re
import struct
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from experiments.asr import (
    kaldi_full,
    kaldi_fusion,
    kaldi_gate,
    kaldi_score,
    small_en,
    small_graph_en,
)

# Weighted edit-risk residual fit, in kaldi_calibration_fit. The last,
# non-additive sequence risk is used during fitting only.
WEIGHTS = (
    0.096005,
    0.059551,
    0.038500,
    0.001335,
    -0.015492,
    -0.052359,
    0.237133,
    -0.348170,
    -0.188927,
    0.057779,
    0.014982,
    -0.152256,
    -0.613596,
    0.515975,
    -0.160699,
    0.171326,
    0.259380,
)


def _lm(path):
    """Local backoff probabilities and the sum of paid backoff penalties."""
    # Same structure as small_en._read, with the extended 32-bit vocabulary.
    with path.open("rb") as f:
        small_en._expect(f, small_en._HEAD)
        bos, eos, unk, order = small_en._INFO.unpack(f.read(small_en._INFO.size))[1::2]
        small_en._expect(f, small_en._STATES)
        (size,) = struct.unpack("<q", f.read(8))
        if order != 4 or size < 1:
            raise ValueError("Invalid four-gram")
        states = np.asarray(np.memmap(path, mode="r", dtype="<i4", offset=f.tell(), shape=size))
        f.seek(4 * size, 1)
        small_en._expect(f, small_en._UNIGRAM)
        (count,) = struct.unpack("<i", f.read(4))
        if not all(0 < i < count for i in (bos, eos, unk)):
            raise ValueError("Invalid four-gram symbols")
        addresses = np.fromfile(f, "<i8", count) - 1
        if len(addresses) != count or addresses[unk] < 0:
            raise ValueError("Missing unknown-word probability")
        small_en._expect(f, small_en._END)
    probs = states.view("<f4")

    @lru_cache(65536)
    def node(seq):
        if len(seq) == 1:
            ptr = int(addresses[seq[0]])
            return ptr, float(probs[ptr])
        parent, _ = node(seq[:-1])
        if parent < 0:
            return -1, None
        n = int(states[parent + 2])
        ids = states[parent + 3 : parent + 3 + 2 * n : 2]
        j = int(ids.searchsorted(seq[-1]))
        if j == n or ids[j] != seq[-1]:
            return -1, None
        ptr = parent + 4 + 2 * j
        code = int(states[ptr])
        if code & 1:
            ptr = parent + (code >> 1)
            return ptr, float(probs[ptr])
        return -1, float(probs[ptr])

    @lru_cache(65536)
    def scores(seq):
        unigram = lp = node(seq[-1:])[1]
        backoff = 0.0
        levels = []
        for length in (2, 3, 4):
            if length <= len(seq):
                hist, _ = node(seq[-length:-1])
                if hist >= 0:
                    _, value = node(seq[-length:])
                    if value is None:
                        penalty = float(probs[hist + 1])
                        lp += penalty
                        backoff += penalty
                    else:
                        lp, backoff = value, 0.0
            levels.append(lp)
        return lp, unigram, levels[0], levels[1], backoff

    def context(seq):
        if not all(0 < w < count for w in seq):
            raise ValueError("Unknown word ID in lattice")
        return scores(tuple(w if addresses[w] >= 0 else unk for w in seq))

    return bos, eos, context


def _lex(lang, words):
    """Follow only requested paths through the one-reading FST in small_lex."""
    phones = {int(i): p for p, i in map(str.split, (lang / "phones.txt").read_text().splitlines())}
    raw = (lang / "L_disambig.fst").read_bytes()
    if not raw.startswith(small_graph_en._PREFIX):
        raise ValueError("Expected expanded English pronunciation graph")
    # State 0 has two arcs. State 1 stores all word starts in output-label order.
    offset = small_graph_en._HEADER + 44 + 12
    (n,) = struct.unpack_from("<q", raw, offset - 8)
    arcs = np.frombuffer(raw, "<i4", 4 * n, offset).reshape(-1, 4)
    word_ids = np.ascontiguousarray(arcs[:, 1])
    starts = np.sort(arcs[arcs[:, 3] >= 4, 3])
    first = offset + n * 16 + 56  # two single-arc silence states

    @lru_cache(16384)
    def features(word):
        i = int(word_ids.searchsorted(word))
        if i >= n or arcs[i, 1] != word:
            raise ValueError(f"No pronunciation for word {word}")
        text = words[word]
        path = [phones[arcs[i, 0]]]
        state = int(arcs[i, 3])
        if state >= 4:
            # Each word-final state has an extra optional silence arc.
            pos = first + (state - 4) * 28 + int(starts.searchsorted(state)) * 16
            while True:
                degree, label = struct.unpack_from("<qi", raw, pos + 4)
                if degree not in (1, 2):
                    raise ValueError("Expected a single phone chain")
                if not phones[label].startswith("#"):
                    path.append(phones[label])
                if degree == 2:
                    break
                pos += 28
        vowels = sum(p[0] in "AEIOU" for p in path)
        return (
            1,
            len(path),
            vowels,
            len(text) <= 2,
            len(path) == 1,
            vowels >= 3,
            text.endswith(("ed", "ing", "ly")),
            text.endswith("s"),
            len(text) >= 7,
            "'" in text,
        )

    return features


def _calibrate(lines, lm, lex, *, lm_only=False):
    """Apply class costs before N-best fitting, or also the arc weights at inference."""
    bos, eos, language = lm
    history = {0: (bos,)}
    finals = set()
    w = WEIGHTS
    for line in lines:
        fields = line.split()
        if len(fields) not in (1, 2, 3, 4):
            raise ValueError("Malformed lattice arc")
        cost = "0,0," if len(fields) in (1, 3) else fields.pop()
        graph, ac, alignment = cost.split(",")
        graph, ac = float(graph), float(ac)
        if alignment or not math.isfinite(graph + ac):
            raise ValueError("Expected finite costs and stripped alignments")
        source = int(fields[0])
        if source not in history:
            raise ValueError("Missing predecessor in expanded lattice")
        seq = history[source]
        lexical = 0.0
        if len(fields) == 1:
            if source in finals:
                raise ValueError("Duplicate final cost")
            finals.add(source)
            seq += (eos,)
        else:
            dest, word = map(int, fields[1:])
            if dest < 0 or word < 0 or dest == source:
                raise ValueError("Invalid lattice arc")
            if word:
                seq += (word,)
                if not lm_only:
                    lexical = sum(a * b for a, b in zip(w[7:], lex(word), strict=True))
            if history.setdefault(dest, seq[-3:]) != seq[-3:]:
                raise ValueError("Ambiguous four-gram history")
            if not word:
                seq = ()
        scores = language(seq) if seq else (0.0,) * 5
        if len(scores) == 6:
            # Correct the LM already charged by Kaldi before applying the same OOF features.
            lp, uni, bi, tri, bo, delta = scores
            graph += delta
        else:
            lp, uni, bi, tri, bo = scores
        if not lm_only:
            shift = w[0] * graph + w[1] * (graph + lp) + w[2] * lp
            shift += w[3] * uni + w[4] * bi + w[5] * tri + w[6] * bo + lexical
            graph += 1.5 * shift
            ac *= 1.0 + 1.5 * w[0]
        yield "\t".join(fields) + f"\t{graph:.9g},{ac:.9g},\n"
    if not finals:
        raise ValueError("Missing lattice final state")


def _original(root, split, work, *, first_pass=False):
    side = ".si" if first_pass else ""
    folder = root / "exp/sat" / f"decode_fourgram_{split}{side}"
    if first_pass:
        # A previous trial can use the same split with a different language table.
        kaldi_full.rescore(root, split, fourgram=True, first_pass=True)
    jobs = int((folder / "num_jobs").read_text())
    if jobs < 1:
        raise ValueError("Expected four-gram lattice shards")
    shards = [folder / f"lat.{i}.gz" for i in range(1, jobs + 1)]
    # Keep the same text export and per-word reward as kaldi_full.gated.
    kaldi_full._run(
        root,
        """
        cd "$1"; shift
        gzip -dc -- "$@" | lattice-copy ark:- ark,t:- |
            lattice-add-penalty --word-ins-penalty=-0.25 ark:- ark:original.ark
        """,
        work,
        *shards,
    )


def _prepare(root, split, work, lm, lex, *, first_pass=False, subset=None):
    _original(root, split, work, first_pass=first_pass)
    kaldi_full._run(
        root,
        """
        cd "$1"
        lattice-rmali ark:original.ark ark:- |
            lattice-expand-ngram --n=4 ark:- ark,t:expanded.txt
        """,
        work,
    )
    frames = {}
    if not first_pass:
        kaldi_full._run(
            root,
            """
            cd "$1"
            lattice-best-path --acoustic-scale=0.06666666666666667 ark:original.ark ark:/dev/null ark,t:ali
            """,
            work,
        )
        with (work / "ali").open() as f:
            for line in f:
                key, *ids = line.split()
                if key in frames:
                    raise ValueError("Repeated alignment key")
                frames[key] = len(ids)
    with (work / "expanded.txt").open() as src, (work / "weighted.txt").open("w") as out:
        for line in src:
            key = line.strip()
            if not key:
                continue
            lines = iter(lambda: src.readline().strip(), "")
            if subset is not None and key not in subset:
                for _ in lines:
                    pass
                continue
            out.write(key + " \n")
            out.writelines(_calibrate(lines, lm, lex))
            out.write("\n")
    index = work / ("si.scp" if first_pass else "sat.scp")
    kaldi_full._run(
        root,
        """
        lattice-scale --acoustic-scale=0.04444444444444444 --lm-scale=0.6666666666666666 \
            "ark:$1" "ark,scp:$2,$3"
        """,
        work / "weighted.txt",
        index.with_suffix(".ark"),
        index,
    )
    keys = kaldi_fusion._ordered_index(index)
    if {k.decode() for k in keys} != (set(frames) if subset is None else subset):
        raise ValueError("Missing or extra calibrated lattice")
    return index, keys, frames


def _fast(tokens, frames):
    clusters = sum(len(re.findall("[aeiouy]+", w.casefold())) for w in tokens)
    return frames > 0 and clusters * 25 >= frames


def _syntax(table, wordfile, lm):
    from .kaldi_syntax import Syntax

    topic = table.with_name("topic.bin")
    previous = table.with_name("previous.bin")
    return Syntax(
        table.read_bytes(),
        wordfile,
        lm,
        topic=topic.read_bytes() if topic.is_file() else None,
        previous=previous.read_bytes() if previous.is_file() else None,
    )


def rerank(root, split, baseline, *, fast=True, capture=None, capture_active=None):
    """Reweight the adapted paths returned by kaldi_full.gated, one sentence at a time."""
    root = Path(root).resolve()
    active = kaldi_gate.by_utterance(root, split)
    if active.keys() != baseline.keys():
        raise ValueError("Expected every gated utterance")
    if capture_active is not None and (capture is not None or capture_active):
        raise ValueError("Use one empty posterior capture at a time")
    if capture is not None and not all(active.values()):
        # The fallback returns SI words. SAT bins cannot measure their coverage.
        raise ValueError("Posterior capture requires every utterance to be adapted")
    if not any(active.values()):
        return dict(baseline)
    # Preserve SI fallbacks in the output, but never train from their unused
    # adapted bins. Full-coverage diagnostics retain the stricter check above.
    if capture_active is not None:
        capture = {}
    wordfile = root / "data/lang_books/words.txt"
    words = kaldi_score._words(wordfile)
    lex = _lex(root / "data/lang_books", words)
    lm = _lm(root / "data/lang_fourgram/G.carpa")
    table = root / "data/lang_fourgram/syntax.bin"
    topic = table.with_name("topic.bin")
    grammar = _syntax(table, wordfile, lm) if table.is_file() else None
    margin = table.with_name("margin.bin")
    if margin.is_file():
        if grammar is None:
            raise ValueError("Word and gap odds require English syntax")
        from .kaldi_margin import Margin

        grammar = Margin(grammar, lex, margin.read_bytes())

    compact = table.with_name("tri.bin")
    neighbors = table.with_name("special.bin")
    if compact.is_file() or neighbors.is_file():
        from .kaldi_tiny import Tiny, Topic

        tiny = Tiny(compact.read_bytes(), neighbors.read_bytes(), wordfile)
        lm = tiny.wrap(lm)
        if grammar is None and topic.is_file():
            grammar = Topic(topic.read_bytes(), tiny)

    def decode(inputs, weights):
        if grammar is None:
            result = kaldi_fusion._decode_scaled(root, work, inputs, weights, words)
            return result, result
        stats = work / "posteriors"
        plain = kaldi_fusion._decode_scaled(root, work, inputs, weights, words, posteriors=stats)
        return plain, grammar.rerank(stats, words, plain, capture=capture)

    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        sat, keys, frames = _prepare(root, split, work, lm, lex)
        if frames.keys() != active.keys():
            raise ValueError("Unmatched SAT utterances")
        first, labels = decode([(f"scp:{sat}", keys)], [1])
        # Use the original MBR sequence for routing, before any grammar changes.
        rapid = {k for k in active if fast and active[k] and _fast(first[k], frames[k])}
        if rapid:
            si, selected, _ = _prepare(root, split, work, lm, lex, first_pass=True, subset=rapid)
            lines = sat.read_bytes().splitlines(keepends=True)
            sat.write_bytes(b"".join(row for row in lines if row.split()[0] in selected))
            pair = [(f"scp:{sat}", kaldi_fusion._ordered_index(sat)), (f"scp:{si}", selected)]
            labels.update(decode(pair, [0.8, 0.2])[1])
    if capture_active is not None:
        if capture.keys() != active.keys():
            raise ValueError("Incomplete adapted posterior records")
        capture_active.update((k, capture[k]) for k, applied in active.items() if applied)
    return {k: labels[k] if adapted else baseline[k] for k, adapted in active.items()}
