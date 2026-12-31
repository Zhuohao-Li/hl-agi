"""Expand both English language models with one backoff cost per new word.

Select words by OpenSLR 11 training unigram probability. At build time, give
each word one pronunciation and disambiguate homophones. At restore, derive
the lexicon, silence transitions and unigram arcs without either dictionary.
The original grammar and compact phrase IDs keep their 16-bit encoding.
New IDs are appended in Kaldi's native 32-bit representation.
"""

import gzip
import hashlib
import lzma
import math
import struct
from collections import Counter
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import small_en, small_graph_en

URL = "https://www.openslr.org/resources/11/librispeech-lexicon.txt"
SHA256 = "d722bc29908cd338ae738edd70f61826a6fca29aaa704a9493f0006773f79d71"
NAME = "rare.xz"
PAIRS = "context.xz"


def _table(path):
    rows = [line.split() for line in path.read_text().splitlines()]
    mapping = {word: int(i) for word, i in rows}
    if list(mapping.values()) != list(range(len(rows))):
        raise ValueError("Expected consecutive labels")
    return mapping


def _disambiguate(lexicon, phones):
    # With word-position phone suffixes, no pronunciation can be a proper
    # prefix of another: every word ends in _S or _E, never _B or _I.
    def label(seq):
        pos = "S" if len(seq) == 1 else "B" + "I" * (len(seq) - 2) + "E"
        return bytes(phones[phone + "_" + tag] for phone, tag in zip(seq, pos, strict=True))

    paths = [label(row.split()) for _, row in sorted(lexicon.items())]
    return _homophones(paths, phones["#0"])


def _homophones(paths, first):
    totals = Counter(paths)
    seen = Counter()
    for i, seq in enumerate(paths):
        if totals[seq] > 1:
            seen[seq] += 1
            paths[i] += bytes([first + seen[seq]])
    # Reserve a final disambiguation symbol for the silence path.
    return max(seen.values(), default=0) + 1, b"\0".join(paths)


def pack(graph, dictionary, lexicon, output, *, extra=100_000):
    """Use OpenSLR 11 unigram rank only. All labels of the small LM stay fixed."""
    from . import arpa, kaldi_variants

    source = lexicon.read_bytes()
    if hashlib.sha256(source).hexdigest() != SHA256:
        raise ValueError("Unexpected LibriSpeech dictionary checksum")
    old = _table(graph / "words.txt")
    rows = (dictionary / "lexicon.txt").read_text().splitlines()
    paths = dict(line.split(maxsplit=1) for line in rows)
    if len(paths) != len(rows) or paths.keys() != old.keys() - {"<eps>", "#0", "<s>", "</s>"}:
        raise ValueError("Mismatched seed vocabulary")
    phones = _table(graph / "phones.txt")
    valid = set((dictionary / "nonsilence_phones.txt").read_text().split())
    new = kaldi_variants.readings(source.decode().splitlines(), valid)
    with gzip.open(arpa.prepare(), "rt") as f:
        logp = kaldi_variants.unigrams(f)
    keys = sorted((logp.keys() & new.keys()) - old.keys(), key=lambda w: (-logp[w], w))[:extra]
    if not 0 < len(keys) == extra:
        raise ValueError("Insufficient vocabulary")
    paths.update({w: new[w][0] for w in keys})
    limit, symbols = _disambiguate(paths, phones)
    # Log10 ARPA probabilities become negative natural logs in eighths.
    score = bytes(round(-8 * math.log(10) * logp[w]) for w in keys)
    words = "\n".join(keys).encode()
    digest = hashlib.sha256((graph / "words.txt").read_bytes()).digest()
    data = b"LEX1" + digest + struct.pack("<III", limit, len(keys), len(words))
    output.mkdir(exist_ok=True, parents=True)
    target = output / NAME
    target.write_bytes(lzma.compress(data + score + words + symbols))
    return target


def _lexicon(symbols, words, phones):
    """The one-reading lexicon has a linear phone chain per word."""
    # Like Kaldi's make_lexicon_fst.py: state 0 starts, 1 loops over words,
    # 2 and 3 emit optional silence. Either word ending has probability 0.5.
    cost = math.log(2)
    state = struct.Struct("<fQ").pack
    arc = struct.Struct("<IIfI").pack
    link, pair = state(math.inf, 1), state(math.inf, 2)
    paths = BytesIO()
    paths.write(link + arc(phones["SIL"], 0, 0, 3))
    paths.write(link + arc(max(phones.values()), 0, 0, 1))
    number = 4
    first = {words["#0"]: arc(phones["#0"], words["#0"], 0, 1)}
    keys = sorted(words.keys() - {"<eps>", "<s>", "</s>", "#0"})
    for key, seq in zip(keys, symbols.split(b"\0"), strict=True):
        w = words[key]
        if not seq or max(seq) >= len(phones):
            raise ValueError("Invalid phone sequence")
        if len(seq) == 1:
            first[w] = arc(seq[0], w, cost, 1) + arc(seq[0], w, cost, 2)
            continue
        first[w] = arc(seq[0], w, -0.0, number)
        for p in seq[1:-1]:
            number += 1
            paths.write(link + arc(p, 0, 0, number))
        paths.write(pair + arc(seq[-1], 0, cost, 1) + arc(seq[-1], 0, cost, 2))
        number += 1
    arcs = b"".join(first[k] for k in sorted(first))
    # Vector standard v2, sorted output labels, start state 0.
    return b"".join(
        (
            small_graph_en._PREFIX + struct.pack("<Qqqq", 0x8140000003, 0, number, 0),
            pair + arc(0, 0, cost, 1) + arc(0, 0, cost, 2),
            state(0, len(arcs) // 16),
            arcs,
            paths.getvalue(),
        )
    )


def _grammar(graph, start, costs):
    """Extend state zero. Unigram-only words return to the empty history."""
    data = bytearray(graph)
    small_graph_en._shape(data)
    position = small_graph_en._HEADER + 4
    (count,) = struct.unpack_from("<q", data, position)
    end = position + 8 + count * 16
    if not 0 < count <= start or end > len(data):
        raise ValueError("Invalid vocabulary size")
    arcs = np.zeros((len(costs), 4), "<u4")
    arcs[:, 0] = arcs[:, 1] = np.arange(start, start + len(costs))
    arcs[:, 2] = costs.view("<u4")
    struct.pack_into("<q", data, position, count + len(costs))
    data[end:end] = arcs.tobytes()
    return data


def _carpa(path, start, costs):
    info, states, offsets = small_en._read(path)
    if start != len(offsets):
        raise ValueError("Invalid four-gram vocabulary size")
    n = len(costs)
    # Append standalone unigram states. Internal relative offsets stay valid.
    addr = np.r_[offsets.astype("<i8") + 1, len(states) + 1 + 3 * np.arange(n, dtype="<i8")]
    leaves = np.zeros((n, 3), "<i4")
    leaves[:, 0] = (-costs).view("<i4")
    tmp = path.with_suffix(".expanded")
    with tmp.open("xb") as out:
        out.write(small_en._HEAD + info + small_en._STATES + struct.pack("<q", len(states) + 3 * n))
        states.tofile(out)
        leaves.tofile(out)
        out.write(small_en._UNIGRAM + struct.pack("<i", len(addr)))
        addr.tofile(out)
        out.write(small_en._END)
    tmp.replace(path)


def _extension(source, labels):
    data = BytesIO(lzma.decompress((source / NAME).read_bytes()))
    digest = hashlib.sha256(labels.read_bytes()).digest()
    if data.read(36) != b"LEX1" + digest:
        raise ValueError("Wrong base vocabulary")
    limit, n, length = struct.unpack("<III", data.read(12))
    costs = np.frombuffer(data.read(n), "u1").astype("<f4") / 8
    names = data.read(length).decode().splitlines()
    words = _table(labels)
    start = len(words)
    words.update({word: start + i for i, word in enumerate(names)})
    if not 0 < n == len(names) == len(words) - start or not 0 < limit < 256:
        raise ValueError("Bad expansion size or duplicate labels")
    return words, costs, limit, data.read()


def _binding(source, lm, *, legacy=False):
    """Bind the extra graph costs to both the word order and quantized language model."""
    with lm.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256")
    lexicon = (source / NAME).read_bytes()
    # Restoring aligned spellings can use a different liblzma version.
    # Bind new contexts to the actual pronunciation records across hosts.
    digest.update(lexicon if legacy else lzma.decompress(lexicon))
    return (b"CTX1" if legacy else b"CTX2") + digest.digest()


def pack_pairs(
    archive,
    source,
    compact,
    labels,
    *,
    amount=None,
    extended=False,
    lexicon=None,
    trigrams=400_000,
    budget=None,
):
    """Rank against the actual restored language model, before extending it."""
    from . import small_context

    if (extended or budget is not None) and lexicon is None:
        raise ValueError("Extended pairs require the OpenSLR pronunciation lexicon")
    words, costs, _, symbols = _extension(source, labels)
    with TemporaryDirectory(dir=source.parent) as tmp:
        root = Path(tmp)
        scratch = root / "data/lang_books/words.txt"
        scratch.parent.mkdir(parents=True)
        scratch.write_bytes(labels.read_bytes())
        lm = small_en.unpack(compact, root, None) / "G.carpa"
        if budget is not None:
            from . import small_compact_context_build

            pairs = small_compact_context_build.pack(
                archive,
                lm,
                words,
                costs,
                symbols,
                _table(labels.parent / "phones.txt"),
                lexicon,
                budget=budget,
            )
        elif extended:
            from . import small_extended_build

            pairs = small_extended_build.pack(
                archive,
                lm,
                words,
                costs,
                symbols,
                _table(labels.parent / "phones.txt"),
                lexicon,
                amount=2_000_000 if amount is None else amount,
                trigrams=trigrams,
            )
        else:
            pairs = small_context.pack(
                archive, lm, words, costs, amount=429431 if amount is None else amount
            )
        (source / PAIRS).write_bytes(_binding(source, lm) + pairs)


def unpack(source, root, *, bin_dir=None):
    """Apply only to a private restored cache before compiling HCLG."""
    graph = root / "data/lang_books"
    lm = root / "data/lang_fourgram"
    if not (graph / "words.txt").samefile(lm / "words.txt"):
        raise ValueError("Wrong base vocabulary")
    words, costs, limit, symbols = _extension(source, graph / "words.txt")
    start = len(words) - len(costs)
    phones = _table(graph / "phones.txt")
    first = phones["#0"]
    phones = {key: i for key, i in phones.items() if i < first}
    phones.update({f"#{i}": first + i for i in range(limit + 1)})
    lexicon = _lexicon(symbols, words, phones)
    from . import small_graph_compact

    path = lm / "G.carpa"
    seed = (graph / "G.fst").read_bytes()
    if seed.startswith(small_graph_compact.SHARED):
        guide = None
        interpolate = False
        if (source / "guide").is_file():
            from .kaldi_tiny import Tiny

            mode = (source / "guide").read_bytes()
            if mode not in (b"", b"mix1"):
                raise ValueError("Unknown English first-pass guide")
            interpolate = mode == b"mix1"
            labels = "".join(f"{w} {i}\n" for w, i in words.items()).encode()
            guide = Tiny(
                (source / "tri.bin").read_bytes(),
                (source / "special.bin").read_bytes(),
                labels,
            )
        seed = small_graph_compact.from_lm(
            seed, path, words["#0"], guide=guide, interpolate=interpolate
        )
    grammar = _grammar(seed, start, costs)
    if (source / PAIRS).is_file():
        from . import small_context

        payload = (source / PAIRS).read_bytes()
        binding = _binding(source, path, legacy=payload.startswith(b"CTX1"))
        if not payload.startswith(binding):
            raise ValueError("Wrong context vocabulary or language model")
        tmp = path.with_suffix(".expanded")
        body = payload[len(binding) :]
        if body.startswith(b"CTX5"):
            from . import small_compact_context

            body = small_compact_context.inflate(words, body)
        small_context.restore(path, tmp, costs, body, bin_dir=bin_dir)
        tmp.replace(path)
    else:
        _carpa(path, start, costs)
    (graph / "G.fst").write_bytes(grammar)
    (graph / "L_disambig.fst").write_bytes(lexicon)
    (graph / "phones/disambig.int").write_text("".join(f"{i}\n" for i in range(first, len(phones))))
    # The shared words.txt hard link keeps the two grammars in sync.
    for name, table in (("words.txt", words), ("phones.txt", phones)):
        (graph / name).write_text("".join(f"{w} {i}\n" for w, i in table.items()))
