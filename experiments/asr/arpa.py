"""Distill a fixed-vocabulary sparse rescoring table from LibriSpeech ARPA.

Source https://www.openslr.org/11/ (OpenSLR SLR11, public domain).
The result stores quantized bonuses, not normalized LM probabilities.
"""

import argparse
import gzip
import math
import struct
import zlib
from hashlib import sha256
from heapq import nlargest
from pathlib import Path
from urllib.request import urlopen

from . import listen
from .speech import CACHE

URL = "https://www.openslr.org/resources/11/3-gram.pruned.3e-7.arpa.gz"
SHA256 = "0e704566429c26e1557f5c4cff922c44655b4a39190bdfde08d71df363b856fe"
FILE = CACHE / "librispeech_lm" / URL.rsplit("/", 1)[1]
HEADER = struct.Struct("<4sIII")


def prepare():
    if not FILE.is_file():
        with urlopen(URL, timeout=120) as source:
            raw = source.read(14_000_000)
        if sha256(raw).hexdigest() != SHA256:
            raise ValueError("Unexpected LibriSpeech language model")
        FILE.parent.mkdir(exist_ok=True, parents=True)
        FILE.write_bytes(raw)
    if sha256(FILE.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Changed LibriSpeech language model")
    return FILE


def probabilities(lines, wanted):
    """Read probabilities and backoff weights of the official three-gram ARPA file."""
    order = 0
    for row in lines:
        row = row.strip().lower()
        if row.startswith("\\"):
            if row == "\\end\\":
                return
            order = {"\\1-grams:": 1, "\\2-grams:": 2, "\\3-grams:": 3}.get(row, 0)
            continue
        if not order or not row:
            continue
        fields = row.split()
        key = tuple(fields[1 : 1 + order])
        if len(key) != order or not wanted.issuperset(key):
            continue
        lp = float(fields[0]) * math.log(10)
        discount = float(fields[1 + order]) * math.log(10) if len(fields) > 1 + order else 0.0
        yield key, lp, discount


def _entries(lines, wanted):
    """Use the lower-order probabilities to estimate how often a rule will fire."""
    unigram, pairs = {}, {}
    for key, lp, _ in probabilities(lines, wanted):
        order = len(key)
        if order == 1:
            unigram[key[0]] = lp
            continue
        if key[-1] not in unigram:
            continue
        gain = lp - unigram[key[-1]]
        if order == 2:
            pairs[key] = lp
            prior = unigram.get(key[0], -99)
            if key[0] == "<s>":
                prior = unigram["</s>"]
        else:
            prior = pairs.get(key[:2], -99) + unigram.get(key[0], -99)
            if key[0] == "<s>":
                prior = pairs.get(key[:2], -99) + unigram["</s>"]
        if gain > 0.2:
            yield order, prior + lp + math.log(gain), key, gain


def _vocab(labels):
    vocab = ["<s>", "</s>", *sorted({word for label in labels for word in label.split()})]
    if len(vocab) > 65535:
        raise ValueError("Too many vocabulary entries")
    return vocab, zlib.crc32("\0".join(vocab).encode())


def extract(lines, labels, pairs=8192, triples=4096):
    if pairs < 0 or triples < 0:
        raise ValueError("Negative language model budget")
    vocab, fingerprint = _vocab(labels)
    ids = {w: i for i, w in enumerate(vocab)}
    buckets = {2: [], 3: []}
    for n, priority, words, gain in _entries(lines, set(vocab)):
        buckets[n].append((priority, words, gain))
    raw = bytearray()
    sizes = []
    for order, limit in [(2, pairs), (3, triples)]:
        keep = sorted(
            (tuple(ids[w] for w in words), round(min(g, 7.95) * 32))
            for _, words, g in nlargest(limit, buckets[order])
        )
        sizes.append(len(keep))
        for pos in range(order):
            raw.extend(struct.pack(f"<{len(keep)}H", *(key[pos] for key, _ in keep)))
        raw.extend(bytes(q for _, q in keep))
    return HEADER.pack(b"HLA1", fingerprint, *sizes) + zlib.compress(raw, 9)


class Associations:
    """Precomputed, positive context gains in nats relative to unigram frequency."""

    context = 2

    def __init__(self, blob, labels):
        vocab, fingerprint = _vocab(labels)
        if len(blob) < HEADER.size:
            raise ValueError("Truncated table")
        magic, expected, n2, n3 = HEADER.unpack_from(blob)
        if magic != b"HLA1" or fingerprint != expected:
            raise ValueError("Wrong recognition vocabulary")
        raw = zlib.decompress(blob[HEADER.size :])
        if len(raw) != 5 * n2 + 7 * n3:
            raise ValueError("Invalid table size")
        self.bonus = {}
        j = 0
        for order, count in [(2, n2), (3, n3)]:
            columns = []
            for _ in range(order):
                columns.append(struct.unpack_from(f"<{count}H", raw, j))
                j += count * 2
            for i, key in enumerate(zip(*columns, strict=True)):
                if max(key) >= len(vocab):
                    raise ValueError("Invalid table index")
                self.bonus[tuple(vocab[k] for k in key)] = raw[j + i] / 32
            j += count

    def gain(self, history, token):
        end = token or "</s>"
        prefix = history or ("<s>",)
        if len(prefix) == 1 and history:
            prefix = ("<s>", *prefix)
        return self.bonus.get((*prefix, end), self.bonus.get((prefix[-1], end), 0.0))


class Reference:
    """Unquantized ARPA log probabilities with conventional suffix backoff.

    Only retain n-grams the given vocabulary can emit. Reading the original
    ARPA archive requires more memory than loading the compact table.
    """

    context = 2

    def __init__(self, lines, labels):
        wanted = set(_vocab(labels)[0])
        self.logp = {}
        self.backoff = {}
        for key, prob, discount in probabilities(lines, wanted):
            self.logp[key] = prob
            if discount:
                self.backoff[key] = discount

    def gain(self, history, token):
        token = token or "</s>"
        prior = self.logp.get((token,))
        if prior is None:
            return 0.0
        prefix = history or ("<s>",)
        if len(prefix) == 1 and history:
            prefix = ("<s>", *prefix)
        value = 0.0
        while prefix:
            if (*prefix, token) in self.logp:
                return value + self.logp[*prefix, token] - prior
            value += self.backoff.get(prefix, 0.0)
            prefix = prefix[1:]
        return value


class Combined:
    """Use the stronger of the local signal and a discounted book association."""

    context = 2

    def __init__(self, local, book):
        self.local = local
        self.book = book

    def gain(self, history, token):
        left = history[-1] if history else None
        local = self.local.unigram(token) - self.local.cost(left, token)
        strength = self.book.gain(history, token)
        return max(local, 0.75 * strength) if strength > 0 else local


def source(labels):
    """Read the verified local OpenSLR file. Never download during inference."""
    if not FILE.is_file() or sha256(FILE.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Prepare the LibriSpeech LM using python -m experiments.asr.arpa")
    with gzip.open(FILE, "rt", encoding="utf8") as fp:
        return Reference(fp, labels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=int, default=8192)
    parser.add_argument("--triples", type=int, default=4096)
    parser.add_argument("--output", type=Path, default=CACHE / "en.arpa-bonus")
    args = parser.parse_args()
    model = listen.load((CACHE / "en-wide.hlc").read_bytes())
    with gzip.open(prepare(), "rt", encoding="utf8") as fp:
        blob = extract(fp, model[2], args.pairs, args.triples)
    args.output.write_bytes(blob)
    print(FILE.stat().st_size, len(blob), len(Associations(blob, model[2]).bonus))


if __name__ == "__main__":
    main()
