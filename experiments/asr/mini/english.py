"""English lattice costs and consensus corrections for the 9.36 MB cache."""

import hashlib
import lzma
import math
import struct
from functools import lru_cache

import numpy as np


def _fourgram(path):
    """Query Kaldi's ConstArpa data with backoff at each successive order."""
    with path.open("rb") as f:

        def expect(marker):
            if f.read(len(marker)) != marker:
                raise ValueError("Unexpected ConstArpa format")

        expect(b"\0B<ConstArpaLm> <LmInfo> ")
        bos, eos, unk, order = struct.unpack("<xixixixi", f.read(20))
        expect(b"</LmInfo> <LmStates> \x08")
        (size,) = struct.unpack("<q", f.read(8))
        if order != 4 or size < 1:
            raise ValueError("Expected a four-gram model")
        states = np.memmap(path, mode="r", dtype="<i4", offset=f.tell(), shape=size)
        states = np.asarray(states)
        f.seek(4 * size, 1)
        expect(b"</LmStates> <LmUnigram> \x04")
        (count,) = struct.unpack("<i", f.read(4))
        if not all(0 < i < count for i in (bos, eos, unk)):
            raise ValueError("Invalid four-gram symbols")
        roots = np.fromfile(f, "<i8", count) - 1
        if len(roots) != count or roots[unk] < 0:
            raise ValueError("Missing unknown-word probability")
        expect(b"</LmUnigram> <LmOverflow> \x04\0\0\0\0</LmOverflow> </ConstArpaLm> ")
    probs = states.view("<f4")

    @lru_cache(65536)
    def node(seq):
        if len(seq) == 1:
            ptr = int(roots[seq[0]])
            return ptr, float(probs[ptr])
        parent, _ = node(seq[:-1])
        if parent < 0:
            return -1, None
        count = int(states[parent + 2])
        ids = states[parent + 3 : parent + 3 + 2 * count : 2]
        index = int(ids.searchsorted(seq[-1]))
        if index == count or ids[index] != seq[-1]:
            return -1, None
        # Odd values encode an offset to a child. Leaves store the log probability.
        entry = parent + 4 + 2 * index
        code = int(states[entry])
        if code & 1:
            ptr = parent + (code >> 1)
            return ptr, float(probs[ptr])
        return -1, float(probs[entry])

    def scores(seq):
        if not all(0 < w < count for w in seq):
            raise ValueError("Unknown word ID in lattice")
        seq = tuple(w if roots[w] >= 0 else unk for w in seq)
        _, score = node(seq[-1:])
        levels = [score]
        backoff = 0.0
        for length in (2, 3, 4):
            if len(seq) >= length:
                hist, _ = node(seq[-length:-1])
                if hist >= 0:
                    _, value = node(seq[-length:])
                    if value is None:
                        penalty = float(probs[hist + 1])
                        score += penalty
                        backoff += penalty
                    else:
                        score, backoff = value, 0.0
            levels.append(score)
        return (*levels, backoff)

    return bos, eos, scores


def _pronunciation(folder, words):
    """Follow each requested word's phone chain in the expanded vector FST."""
    phones = {
        int(i): p for p, i in map(str.split, (folder / "phones.txt").read_text().splitlines())
    }
    raw = (folder / "L_disambig.fst").read_bytes()
    if not raw.startswith(
        struct.pack("<II6sI8sII", 0x7EB2FDD6, 6, b"vector", 8, b"standard", 2, 0)
    ):
        raise ValueError("Expected a vector pronunciation graph")
    # Skip the file header, two initial arcs and the next state header.
    pos = 66 + 44 + 12
    (n,) = struct.unpack_from("<q", raw, pos - 8)
    arcs = np.frombuffer(raw, "<i4", 4 * n, pos).reshape(-1, 4)
    ids = np.ascontiguousarray(arcs[:, 1])
    starts = np.sort(arcs[arcs[:, 3] >= 4, 3])
    first = pos + 16 * n + 56

    @lru_cache(16384)
    def cost(word):
        i = int(ids.searchsorted(word))
        if i == n or ids[i] != word:
            raise ValueError(f"No pronunciation for word {word}")
        text = words[word].casefold()
        path = [phones[arcs[i, 0]]]
        state = int(arcs[i, 3])
        if state >= 4:
            # Word-final states include a second arc for optional silence.
            offset = first + 28 * (state - 4) + 16 * int(starts.searchsorted(state))
            while True:
                degree, label = struct.unpack_from("<qi", raw, offset + 4)
                if degree not in (1, 2):
                    raise ValueError("Expected a single phone chain")
                if not phones[label].startswith("#"):
                    path.append(phones[label])
                if degree == 2:
                    break
                offset += 28
        vowels = sum(p[0] in "AEIOU" for p in path)
        # Frozen edit-risk calibration, including short words and suffixes.
        return sum(
            (
                -0.348170,
                -0.188927 * len(path),
                0.057779 * vowels,
                0.014982 * (len(text) <= 2),
                -0.152256 * (len(path) == 1),
                -0.613596 * (vowels >= 3),
                0.515975 * text.endswith(("ed", "ing", "ly")),
                -0.160699 * text.endswith("s"),
                0.171326 * (len(text) >= 7),
                0.259380 * ("'" in text),
            )
        )

    return cost


def _classes(lm, language):
    """Back off missed word sequences to classes and frequent neighbors."""
    grammar = (lm / "tri.bin").read_bytes()
    binding = hashlib.sha256(grammar).digest()
    neighbors = (lm / "special.bin").read_bytes()
    header = struct.Struct("<4s32sIBBBB")
    magic, digest, n, k, q, bw, flag = header.unpack_from(grammar)
    if (magic, k, q, bw, flag) != (b"TC03", 160, 2, 4, 15):
        raise ValueError("Expected the calibrated 160-class English grammar")
    vocab = (lm / "words.txt").read_bytes()
    if (
        hashlib.sha256(vocab).digest() != digest
        or len(vocab.splitlines()) != n
        or neighbors[:32] != binding
    ):
        raise ValueError("Incompatible English language tables")
    raw = lzma.decompress(grammar[header.size :])
    group = np.frombuffer(raw, "u1", n)
    unigram = np.frombuffer(raw, "i1", n, n).astype("f4") / 4
    pair = np.frombuffer(raw, "i1", k * k, 2 * n).reshape(k, k).astype("f4") / bw
    start = 2 * n + k * k
    mask = np.unpackbits(np.frombuffer(raw, "u1", k**3 // 8, start)).astype(bool)
    values = np.frombuffer(raw, "i1", offset=start + k**3 // 8)
    if len(values) != mask.sum() or group.max() >= k:
        raise ValueError("Malformed English class table")
    cube = np.zeros(k**3, "f4")
    cube[mask] = values
    triple = cube.reshape(k, k, k)
    triple /= q

    raw = lzma.decompress(neighbors[32:])
    m = len(raw) // (4 + 2 * k)
    ids = np.frombuffer(raw, "<u4", m)
    if not m or ids.min() == 0 or ids.max() >= n or len(np.unique(ids)) != m:
        raise ValueError("Invalid frequent-word IDs")
    rank = np.zeros(n, "i4")
    rank[ids] = 1 + np.arange(m)
    left, right = np.zeros((2, m + 1, k), "i1")
    left[1:], right[1:] = np.frombuffer(raw, "i1", offset=4 * m).reshape(2, m, k)

    @lru_cache(65536)
    def smooth(seq):
        uni, bi, tri, lp, bo = language(seq)
        a, b = seq[-2:]
        u, v = group[a], group[b]
        extra = float(triple[group[seq[-3]], u, v]) if len(seq) >= 3 else 0.0
        cls = float(unigram[b] + pair[u, v]) + extra
        special = int(left[rank[b], u]) + int(right[rank[a], v])
        # Trust class evidence most when the four-gram backed off to a unigram.
        first = lp == uni + bo
        coeff = 0.841 if first else 0.243 if lp == bi + bo else 0.119
        score = 0.9 * (lp + coeff * (cls - lp + 0.5 * bo))
        score += 0.205 * extra + 1.47 * special / 8
        if first:
            score -= 0.096
            if rank[a] and rank[b]:
                score += 0.311 + 0.159 * bo
        return score, uni, bi, tri, bo, lp - score

    return smooth, binding, n


def _topic(lm, binding, n):
    """Resolve alternatives using words 4–12 positions away from the candidate."""
    payload = (lm / "topic.bin").read_bytes()
    if payload[:36] != b"TT01" + binding:
        raise ValueError("Incompatible topic table")
    packed = np.frombuffer(lzma.decompress(payload[36:]), "i1")
    vectors = np.stack(((packed << 4) >> 4, packed >> 4), axis=-1).reshape(n, 8)
    if np.any(vectors == -8):
        raise ValueError("Invalid topic coefficient")
    vectors *= 18

    def support(word, context, total):
        vector = vectors[word]
        other = total - vector if word in context else total
        return float(other @ vector) / (4 * 64 * 64)

    def revise(bins):
        rows = [row for row in bins if row[0][0]]
        original = [row[0][0] for row in rows]
        result = original.copy()
        for i, row in enumerate(rows):
            top, prior = row[0]
            if len(row) < 2 or prior <= 0:
                continue
            context = set(original[max(0, i - 12) : max(0, i - 3)] + original[i + 4 : i + 13])
            if not context:
                continue
            total = vectors[list(context)].sum(0, dtype=np.int32)
            limit = prior * math.exp(-3.2)
            best = support(top, context, total)
            for word, prob in row[1:]:
                if word and prob > 0 and prob >= limit:
                    value = math.log(prob / prior) + support(word, context, total)
                    if value > best:
                        best, result[i] = value, word
        return result

    return revise


def _arcs(lines, bos, eos, smooth, pronunciation):
    history = {0: (bos,)}
    finals = set()
    for line in lines:
        fields = line.split()
        if not 1 <= len(fields) <= 4:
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
                raise ValueError("Duplicate final state")
            finals.add(source)
            seq += (eos,)
        else:
            dest, word = map(int, fields[1:])
            if dest < 0 or word < 0 or dest == source:
                raise ValueError("Invalid lattice arc")
            if word:
                seq += (word,)
                lexical = pronunciation(word)
            if history.setdefault(dest, seq[-3:]) != seq[-3:]:
                raise ValueError("Ambiguous four-gram history")
            if not word:
                seq = ()
        lp, uni, bi, tri, bo, delta = smooth(seq) if seq else (0.0,) * 6
        graph += delta
        shift = 0.096005 * graph + 0.059551 * (graph + lp) + 0.038500 * lp
        shift += 0.001335 * uni - 0.015492 * bi - 0.052359 * tri + 0.237133 * bo + lexical
        graph += 1.5 * shift
        ac *= 1.0 + 1.5 * 0.096005
        yield "\t".join(fields) + f"\t{graph:.9g},{ac:.9g},\n"
    if not finals:
        raise ValueError("Missing lattice final state")


def reweight(lm, words, lattices, output):
    """Rewrite expanded, alignment-free text lattices and return a posterior-bin scorer."""
    bos, eos, language = _fourgram(lm / "G.carpa")
    pronunciation = _pronunciation(lm.parent / "lang_books", words)
    smooth, binding, n = _classes(lm, language)
    revise = _topic(lm, binding, n)
    with lattices.open() as src, output.open("w") as dst:
        for line in src:
            if key := line.strip():
                dst.write(key + " \n")
                lines = iter(lambda: src.readline().strip(), "")
                dst.writelines(_arcs(lines, bos, eos, smooth, pronunciation))
                dst.write("\n")
    return revise
