"""Prune an English Kaldi 4-gram into quantized phrase lists.

Only packing sees the original OpenSLR 11 LM. Traverse the trie in breadth-first
order, keeping a phrase only under a retained prefix. Repeated phrases share
their history. At deployment rebuild Kaldi's relative addresses, leaf flags and
sorted outgoing arcs from per-prefix counts and gaps in word frequency rank.
The larger G.carpa is scratch for the existing lattice rescorer.

Binary layout follows Kaldi src/lm/const-arpa-lm.{h,cc} (new little-endian
format, 16-bit vocabulary IDs, no pointer overflow for these models).
"""

import bz2
import hashlib
import struct
import zlib
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

_HEAD = b"\0B<ConstArpaLm> <LmInfo> "
_STATES = b"</LmInfo> <LmStates> \x08"
_UNIGRAM = b"</LmStates> <LmUnigram> \x04"
_END = b"</LmUnigram> <LmOverflow> \x04\0\0\0\0</LmOverflow> </ConstArpaLm> "
_NAME = "english.lm"
_INFO = struct.Struct("<BiBiBiBi")


def _expect(f, marker):
    if f.read(len(marker)) != marker:
        raise ValueError("Unexpected Kaldi LM layout")


def _read(path):
    with path.open("rb") as f:
        _expect(f, _HEAD)
        info = f.read(_INFO.size)
        fields = _INFO.unpack(info)
        if fields[::2] != (4,) * 4 or fields[-1] != 4:
            raise ValueError("Expected a four-gram")
        _expect(f, _STATES)
        (n,) = struct.unpack("<q", f.read(8))
        if not 0 < n < (1 << 30):
            raise ValueError("Unsupported state block size")
        states = np.memmap(path, mode="r", dtype="<i4", offset=f.tell(), shape=(n,))
        f.seek(4 * n, 1)
        _expect(f, _UNIGRAM)
        (size,) = struct.unpack("<i", f.read(4))
        if not 0 < size < 65536 or not all(0 < i < size for i in fields[1:6:2]):
            raise ValueError("Unsupported vocabulary IDs")
        # Kaldi stores one plus each unigram offset. Zero means absent.
        address = np.fromfile(f, "<i8", size).astype("i4") - 1
        _expect(f, _END)
        return info, states, address


def _owners(count):
    return np.repeat(np.arange(len(count), dtype="i4"), count)


def _arcs(address, count, owner):
    # Three header cells per state; then two cells per child (word, code).
    base = address + 3 - 2 * (np.cumsum(count, dtype="i4") - count)
    return base[owner] + 2 * np.arange(len(owner), dtype="i4")


def _children(states, address):
    count = np.where(address >= 0, states[address + 2], 0)
    owner = _owners(count)
    arc = _arcs(address, count, owner)
    words = states[arc].astype("u2")
    code = states[arc + 1]
    # Odd means relative pointer. Even means an inline log probability.
    child = np.where(code & 1, address[owner] + (code >> 1), -1)
    prob = np.where(code & 1, states[child], code).view("f4")
    return owner, words, prob, child


def _encode(words, logp, count=None, backoff=None, *, blocksort=False):
    parts = []
    delta = np.diff(words, prepend=np.uint16(0))
    if count is not None:
        starts = (np.cumsum(count, dtype="i4") - count)[count > 0]
        delta[starts] = words[starts]
        # Most contexts have no continuation. Reserve 255 for larger lists.
        parts.extend([count.clip(max=255).astype("u1"), count[count >= 255].astype("<u2")])
        parts.append((np.rint(-4 * backoff[count > 0]) + 16).clip(0, 255).astype("u1"))
    parts.extend([delta.astype("u1"), (delta >> 8).astype("u1")])
    parts.append(np.rint(-4 * logp).clip(0, 255).astype("u1"))
    raw = b"".join(a.tobytes() for a in parts)
    data = bz2.compress(raw) if blocksort else zlib.compress(raw, 4)
    return struct.pack("<II", len(words), len(data)) + data


def _lookup(index, histories, owner, ids, low):
    # The suffix probability is the first explicit shorter context, with the
    # backoff of each missing level. -1 means the suffix prefix was pruned.
    keys, order, prob, backoff = index
    out = np.empty(len(ids), "i4")
    for start in range(0, len(ids), 2_000_000):
        sl = slice(start, start + 2_000_000)
        ctx = histories[owner[sl]]
        target = (ctx.astype("i8") << 16) + ids[sl]
        by_key = target.argsort()
        pos = np.empty_like(by_key)
        pos[by_key] = keys.searchsorted(target[by_key]).clip(max=len(keys) - 1)
        hit = keys[pos] == target
        out[sl] = np.where(hit, order[pos], -1)
        low[sl] += np.where(ctx >= 0, backoff[ctx], 0)
        low[sl] = np.where(hit, prob[order[pos]], low[sl])
    return out


def _visit_adjustment(states, address, bow, freq, weight):
    """Estimate how often a history appears, up to an order-specific constant.

    Under absolute discounting, the mass held for shorter histories is roughly
    discount * distinct followers / visits. Kaldi gives us the number of
    followers and the log backoff multiplier. The latter is only a proxy for
    that mass, so blend in the transition-based prior on a log scale.
    """
    n = np.where(address >= 0, states[address + 2], 0)
    proxy = np.log(n.clip(min=1).astype("f4")) - bow
    return np.where(n > 0, weight * (proxy - freq), 0)


def _implicit_rank(info, words, scores):
    # Stable ties use the original word ID. BOS inherits the EOS frequency.
    bos, eos = _INFO.unpack(info)[1:4:2]
    if (words == bos).sum() != 1 or (words == eos).sum() != 1 or bos == eos:
        raise ValueError("Missing or ambiguous English sentence boundary")
    key = scores.copy()
    key[words == bos] = scores[words == eos]
    return words[np.argsort(-key, kind="stable")]


def _encode_lm(
    info,
    states,
    address,
    limit,
    *,
    coverage=False,
    entropy=False,
    predictive=False,
    half_nat=False,
    implicit=False,
):
    predictive = predictive or half_nat or implicit
    coverage = coverage or predictive
    entropy = entropy or predictive
    # Unigrams and backoffs retain the legacy quarter-log step.
    q = 2 if half_nat else 4
    bos, eos = _INFO.unpack(info)[1:4:2]
    uni = np.where(address >= 0, states[address], 0).view("f4")
    words = np.flatnonzero(address >= 0).astype("u2")
    address = address[words]
    freq = uni[words]
    blob = info + struct.pack("<I", len(uni)) + _encode(words, freq, blocksort=coverage or entropy)
    if entropy:
        levels = [(words, np.rint(4 * freq).clip(-255, 0) / 4, None, None)]
    # Each sentence starts as often as it ends. Ignore the BOS sentinel.
    freq[words == bos] = uni[eos]
    indexes = []
    last = suffix = None
    fractions = (0.34, 0.40, 0.26) if coverage else (0.36, 0.33, 0.31)
    if predictive:
        fractions = (12 / 39, 15 / 39, 12 / 39)
    if half_nat:
        # Coarser likelihoods buy more distinct continuations per byte.
        # Use some of that extra capacity for middle-order histories.
        fractions = (58 / 189, 75 / 189, 56 / 189)
    for order, fraction in enumerate(fractions, 2):
        owner, ids, prob, child = _children(states, address)
        if not len(ids):
            raise ValueError("No four-gram continuations")
        if order == 2:
            # Estimate visits from the actual bigram transitions.
            prior = pi = np.exp(freq)
            transition = np.exp(prob)
            for _ in range(3):
                visits = np.bincount(ids, weights=pi[owner] * transition, minlength=len(uni))
                visits[bos] = visits[eos]
                pi = visits[words] + 0.15 * prior
                pi /= pi.sum()
            del transition
            freq = np.log(pi.clip(min=1e-12)).astype("f4")
            if implicit:
                ranked = _implicit_rank(info, words, levels[0][1])
            else:
                ranked = words[np.argsort(-freq, kind="stable")]
                blob += ranked.astype("<u2").tobytes()
            rank = np.zeros(len(uni), "u2")
            rank[ranked] = np.arange(len(words))

        # Test the actual shorter phrase that would replace each entry.
        bow = np.where(address >= 0, states[address + 1], 0).view("f4")
        low = uni[ids]
        if predictive:
            # Score against the suffix costs available after quantization.
            low = np.rint(4 * low) / 4
        if order >= 3:
            shorter = _lookup(indexes[0], last, owner, ids, low)
        if order == 4:
            _lookup(indexes[1], suffix, owner, ids, low)
        joint = freq[owner] + prob
        lower_prob = np.exp(low)
        covered = np.bincount(owner, weights=lower_prob, minlength=len(address))
        total = np.bincount(owner, weights=np.exp(prob), minlength=len(address))
        total += np.exp(bow) * (1 - covered.clip(max=1))
        del covered
        # The cost of replacing p by a backoff q, per unit mass, is
        # (p log(p/q) - p + q) / p = exp(log q - log p) - 1 - (log q - log p).
        low -= prob
        low += bow[owner]
        score = np.expm1(low)
        score -= low
        del low
        np.maximum(score, 1e-5, out=score)
        np.log(score, out=score)
        score *= 0.75 if coverage else 0.50
        score += joint
        if coverage and order > 2:
            # The product of transition probabilities gets less reliable as
            # the history grows. Do not feed this adjustment back into joint.
            weight = 0.5 if order == 3 else 0.75
            if predictive:
                weight = 0.8 if order == 3 else 1
            score += _visit_adjustment(states, address, bow, freq, weight)[owner]
        score += 0.04 * (prob - uni[ids])
        if order > 2:
            score += 0.09 * prob
        if order < 4:
            if predictive:
                # Pruning a prefix also drops every phrase below it. Estimate
                # downstream support from fanout and the remaining backoff mass.
                active = child >= 0
                ptr = child[active]
                support = np.log(states[ptr + 2].clip(min=1).astype("f4"))
                support -= states[ptr + 1].view("f4")
                score[active] += 2.1 + 0.5 * support
                del active, ptr, support
            else:
                score += (0.9 if coverage else 0.6) * (child >= 0)
        k = min(len(ids), max(1, int(limit * fraction)))
        selected = np.flatnonzero(score >= np.partition(score, -k)[-k])
        del score
        # Group siblings, then order by frequency to store small rank gaps.
        key = (owner[selected].astype("i8") << 16) + rank[ids[selected]]
        keep = selected[np.argsort(key)]
        del selected, key
        count = np.bincount(owner[keep], minlength=len(address)).astype("i4")
        # Recover most of the discarded mass, without raising backoff above 1.
        total -= np.bincount(owner[keep], weights=np.exp(prob[keep]), minlength=len(count))
        remain = 1 - np.bincount(owner[keep], weights=lower_prob[keep], minlength=len(count))
        target = np.log(total.clip(min=0.001) / remain.clip(min=0.001)).astype("f4")
        bow += 0.68 * (np.clip(target, bow, np.maximum(bow, 0)) - bow)
        del total, remain, target, lower_prob
        kept_prob = prob[keep]
        if predictive:
            # A retained leaf has no state in the decoder, hence zero backoff.
            bow[count == 0] = 0
            bow = np.rint(4 * bow) / 4
            kept_prob = np.rint(q * kept_prob) / q
        if entropy:
            levels.append((rank[ids[keep]], kept_prob, count, bow))
        else:
            blob += _encode(rank[ids[keep]], kept_prob, count, bow, blocksort=coverage)
        freq, address = joint[keep], child[keep]

        if order < 4:
            last = ids[keep]
            ctx = owner[keep]
            if order == 2:
                ctx = words[ctx]
                expanded = np.zeros(len(uni), "f4")
                expanded[words] = bow
                bow = expanded
            else:
                suffix = shorter[keep]
                del shorter
            keys = (ctx.astype("i8") << 16) + last
            idx = np.argsort(keys).astype("i4")
            indexes.append((keys[idx], idx, kept_prob, bow))
            del keys, ctx
        del owner, ids, prob, child, joint, keep
    if entropy:
        from . import small_en_entropy

        del indexes, shorter, suffix
        # Short streams otherwise spend a disproportionate number of bytes
        # initializing independent entropy states for each field.
        blob += small_en_entropy.encode_body(
            levels,
            ranked,
            q=q,
            compact=implicit or limit < 3_000_000,
            lanes=128 if implicit else 512,
        )
    return blob


def pack(
    root,
    output,
    budget=47_500_000,
    *,
    coverage=False,
    entropy=False,
    predictive=False,
    half_nat=False,
    implicit=False,
    cascade=False,
):
    """Estimate the backoff distribution again after a first, gentler cut."""
    folder = Path(root) / "data/lang_fourgram"
    digest = hashlib.sha256((folder / "words.txt").read_bytes()).digest()
    source = folder / "G.carpa"
    if cascade:
        # Select from the adjusted probabilities of the 39M-phrase shortlist.
        # It is training scratch only. No previous release is an input.
        with TemporaryDirectory() as scratch:
            short = Path(scratch) / "G.carpa"
            body = _encode_lm(*_read(source), 39_000_000, predictive=True)
            _write(BytesIO(body), short, bz2.decompress, entropy=True)
            return _fit(_read(short), digest, output, budget, half_nat=half_nat, implicit=True)
    return _fit(
        _read(source),
        digest,
        output,
        budget,
        coverage=coverage,
        entropy=entropy,
        predictive=predictive,
        half_nat=half_nat,
        implicit=implicit,
    )


def _fit(
    model,
    digest,
    output,
    budget,
    *,
    coverage=False,
    entropy=False,
    predictive=False,
    half_nat=False,
    implicit=False,
):
    # Estimate capacity for each codec, then check actual bytes. Block sorting
    # buys more entries at the cost of slower offline packing and restoration.
    version = b"EN4B" if coverage else b"EN4A"
    limit = budget * 2845 // 4660 if coverage else budget * 54 // 95
    if entropy:
        # The 34 MB setting keeps exactly the same phrase capacity as 46.6 MB in EN4B.
        version = b"EN4D"
        limit = budget * 2845 // 3400
    if predictive or half_nat or implicit:
        version = b"EN4J" if implicit else b"EN4D"
        # Fixed vocabulary and suffix costs occupy more of the smallest files.
        limit = budget * 13 // 20 if budget <= 3_000_000 else budget * 39 // 48
        if half_nat:
            limit = budget * 189 // 202
    while limit > 0:
        body = _encode_lm(
            *model,
            limit,
            coverage=coverage,
            entropy=entropy,
            predictive=predictive,
            half_nat=half_nat,
            implicit=implicit,
        )
        payload = version + digest + body
        if len(payload) <= budget:
            Path(output).mkdir(parents=True, exist_ok=True)
            path = Path(output) / _NAME
            path.write_bytes(payload)
            return path
        limit = int(limit * 0.97 * budget / len(payload))
    raise ValueError("English language model budget too small")


def _decode(f, previous, decompress=zlib.decompress):
    length, size = struct.unpack("<II", f.read(8))
    raw = BytesIO(decompress(f.read(size)))
    count = backoff = None
    if previous:
        count = np.frombuffer(raw.read(previous), "u1").astype("i4")
        extended = count == 255
        count[extended] = np.frombuffer(raw.read(2 * extended.sum()), "<u2")
        if count.sum() != length:
            raise ValueError("Inconsistent child counts")
        backoff = np.zeros(previous, "f4")
        backoff[count > 0] = (
            16 - np.frombuffer(raw.read((count > 0).sum()), "u1").astype("f4")
        ) / 4
    low, high, score = np.frombuffer(raw.read(), "u1").reshape(3, length)
    words = np.cumsum(low + (high.astype("u2") << 8), dtype="u2")
    if previous:
        starts = np.cumsum(count, dtype="i4") - count
        words -= np.repeat(np.where(starts, words[starts - 1], 0), count)
    return words, -score.astype("f4") / 4, count, backoff


def _write(f, path, decompress=zlib.decompress, *, entropy=False, implicit=False):
    info = f.read(_INFO.size)
    (size,) = struct.unpack("<I", f.read(4))
    levels = [_decode(f, 0, decompress)]
    words = levels[0][0]
    if implicit:
        ranked = _implicit_rank(info, words, levels[0][1])
    else:
        ranked = np.frombuffer(f.read(2 * len(words)), "<u2")
    if not np.array_equal(np.sort(ranked), words):
        raise ValueError("Invalid word rank permutation")
    if entropy:
        from . import small_en_entropy

        levels = small_en_entropy.decode_body(f, levels[0], ranked, lanes=128 if implicit else 512)
    # All unigrams get states. Longer leaves only need the parent arc.
    offsets = []
    total = 0
    for order in range(3):
        if not entropy:
            levels.append(_decode(f, len(levels[-1][0]), decompress))
        count = levels[order + 1][2]
        widths = 2 * count + (3 * (count > 0) if order else 3)
        offsets.append(total + np.cumsum(widths, dtype="i4") - widths)
        total += int(widths.sum())
    if total >= 1 << 30 or f.read(1):
        raise ValueError("Invalid English phrase table")
    states = np.zeros(total, "<i4")
    for i, off in enumerate(offsets):
        ids, prob, count, backoff = levels[i + 1]
        active = count > 0 if i else np.ones(len(count), bool)
        header = off[active]
        states[header] = levels[i][1][active].view("i4")
        states[header + 1] = backoff[active].view("i4")
        states[header + 2] = count[active]
        owner = _owners(count)
        arc = _arcs(off, count, owner)
        code = prob.view("i4") & -2
        if i + 1 < len(offsets):
            inner = levels[i + 2][2] > 0
            code[inner] = 2 * (offsets[i + 1][inner] - off[owner[inner]]) + 1
        # Kaldi binary-searches each child list by the original word ID.
        ids = ranked[ids]
        order = np.argsort((owner.astype("i8") << 16) + ids)
        states[arc], states[arc + 1] = ids[order], code[order]
    uni = np.zeros(size, "<i8")
    uni[words] = offsets[0] + 1
    with path.open("wb") as out:
        out.write(_HEAD + info + _STATES + struct.pack("<q", total))
        states.tofile(out)
        out.write(_UNIGRAM + struct.pack("<i", size))
        uni.tofile(out)
        out.write(_END)


def unpack(source, root, bin_dir):
    """Rebuild a temporary Kaldi LM after restoring the shared book graph."""
    words = Path(root) / "data/lang_books/words.txt"
    digest = hashlib.sha256(words.read_bytes()).digest()
    output = Path(root) / "data/lang_fourgram"
    output.mkdir(parents=True, exist_ok=True)
    with (Path(source) / _NAME).open("rb") as f, TemporaryDirectory(dir=output) as tmp:
        version = f.read(4)
        if version not in (b"EN4A", b"EN4B", b"EN4D", b"EN4J"):
            raise ValueError("Unsupported English language model version")
        if f.read(32) != digest:
            raise ValueError("English language model and word IDs do not match")
        path = Path(tmp) / "G.carpa"
        codec = zlib.decompress if version == b"EN4A" else bz2.decompress
        _write(f, path, codec, entropy=version in (b"EN4D", b"EN4J"), implicit=version == b"EN4J")
        (output / "words.txt").hardlink_to(words.resolve())
        path.replace(output / path.name)
    return output
