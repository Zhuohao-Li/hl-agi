"""Rescore Mandarin direct lattices with an unpruned modified Kneser–Ney 4-gram.

Prepare mandarin_text and the three local WMT News Crawl archives described
in kaldi_news first. This module fetches nothing. Use
python -m experiments.asr.kaldi_charlm .cache/kaldi/scale/zh
once, then predict() uses only the compiled LM, graph and decoder artifacts.
"""

import argparse
import gzip
import json
import math
import re
import shutil
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile

import numpy as np

from . import kaldi_fusion, kaldi_gate, kaldi_news, kaldi_score, mandarin_text
from .speech import CACHE

DIRECTORY = CACHE / "kaldi_charlm"
ORDER = 4
WORDS = "exp/sat/graph_direct/words.txt"
OLD = "data/lang_dense"
BLEND_SYSTEMS = ("wide", "corpus", "context")


def _vocabulary(root):
    text = (root / WORDS).read_bytes()
    if text != (root / OLD / "words.txt").read_bytes():
        raise ValueError("The direct and dense vocabularies disagree")
    rows = [line.split() for line in text.decode().splitlines()]
    vocab = {w: int(i) for w, i in rows}
    if (
        set(vocab.values()) != set(range(len(rows)))
        or vocab.get("<eps>") != 0
        or {word for word in vocab if len(word) != 1} != {"<eps>", "<unk>", "<s>", "</s>", "#0"}
        or len(rows) ** ORDER > 2**64
    ):
        raise ValueError("Expected consecutive direct character IDs fitting uint64")
    return vocab


def _counts(rows, vocab):
    """Pack n-grams into base-|V| integers and count without crossing boundaries."""
    base = len(vocab)
    ids = np.full(65536, vocab["<unk>"], dtype=np.uint16)
    for word, code in vocab.items():
        if len(word) == 1 and ord(word) < len(ids):
            ids[ord(word)] = code
    ids[:3] = (0, vocab["<s>"], vocab["</s>"])
    text = "\1" + "\2\0\1".join(rows) + "\2\0"
    text = re.sub("[^\x00-\uffff]", "\ufffd", text)
    seq = ids[np.frombuffer(text.encode("utf-16le"), "<u2")]
    valid = seq != 0
    codes = seq.astype(np.uint64)
    tables = []
    for n in range(ORDER):
        if n:
            codes = codes[:-1] * base + seq[n:]
            valid = valid[:-1] & (seq[n:] != 0)
        keys, freq = np.unique(codes[valid], return_counts=True)
        if not len(keys):
            raise ValueError("Corpus too short for the requested order")
        if n:
            # Lower orders count distinct left neighbors. Initial spans keep
            # their raw counts because they have no predecessor.
            prev, counts = tables[-1]
            has_left = prev // base ** (n - 1) != vocab["<s>"]
            suffix, distinct = np.unique(keys % base**n, return_counts=True)
            if not np.array_equal(prev[has_left], suffix):
                raise ValueError("Inconsistent n-gram suffixes")
            counts[has_left] = distinct
        tables.append((keys, freq))
    tables[0][1][tables[0][0] == vocab["<s>"]] = 0
    return tables


def _discount(counts):
    # Chen and Goodman's modified Kneser–Ney discounts for 1, 2, 3+ events.
    n = np.bincount(np.minimum(counts, 5), minlength=6)
    if np.all(n[1:5]):
        y = n[1] / (n[1] + 2 * n[2])
        i = np.arange(1, 4)
        d = i - (i + 1) * y * n[2:5] / n[1:4]
        if np.all((d > 0) & (d < i)):
            return d[np.minimum(counts, 3) - 1]
    return np.full(len(counts), 0.75)


def _levels(tables, vocab):
    base, eos = len(vocab), vocab["</s>"]
    prev, counts = tables[0]
    p = counts / counts.sum()
    for n, (keys, freq) in enumerate(tables[1:], 1):
        hist = keys // base
        start = np.r_[0, np.flatnonzero(hist[1:] != hist[:-1]) + 1]
        children = np.diff(np.r_[start, len(keys)])
        if not np.array_equal(hist[start], prev[prev % base != eos]):
            raise ValueError("Inconsistent n-gram histories")
        total = np.add.reduceat(freq, start)
        discount = _discount(freq)
        remaining = np.add.reduceat(discount, start) / total
        backoff = np.ones(len(prev))
        backoff[prev % base != eos] = remaining
        yield prev, p, backoff
        # Explicit successors also receive the interpolated lower-order mass.
        lower = p[np.searchsorted(prev, keys % base**n)]
        p = (freq - discount) / np.repeat(total, children) + lower * np.repeat(remaining, children)
        prev = keys
    yield prev, p, None


def _write(stream, tables, vocab, *, levels=None):
    base = len(vocab)
    stream.write("\\data\\\n")
    for n, (keys, _) in enumerate(tables, 1):
        stream.write(f"ngram {n}={len(keys)}\n")
    if levels is None:
        levels = _levels(tables, vocab)
    for n, (keys, p, backoff) in enumerate(levels, 1):
        stream.write(f"\n\\{n}-grams:\n")
        last = -1
        if backoff is not None:
            backoff = np.log10(backoff)
        for i, code in enumerate(keys):
            hist, word = divmod(int(code), base)
            if hist != last:
                last, prefix = hist, ""
                while hist:
                    hist, item = divmod(hist, base)
                    prefix = f"{item} " + prefix
            suffix = ""
            if backoff is not None and word != vocab["</s>"]:
                suffix = f"\t{backoff[i]:.7f}"
            value = math.log10(p[i]) if p[i] else -99
            stream.write(f"{value:.7f}\t{prefix}{word}{suffix}\n")
    stream.write("\n\\end\\\n")


def _digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _config(root, *, news_stride=1, sparse=False):
    if type(news_stride) is not int or news_stride < 0:
        raise ValueError("Invalid Mandarin news stride")
    config = {
        "order": ORDER,
        "words": _digest(root / WORDS),
        "old_lm": _digest(root / OLD / "G.fst"),
        "aishell": mandarin_text.SHA256,
        "news": {str(y): digest for y, digest in kaldi_news.SOURCES.items()} if news_stride else {},
    }
    if sparse:
        if news_stride != 1:
            raise ValueError("Sparse Mandarin model requires complete training data")
        config["sparse"] = "ZWP1"
    if news_stride != 1:
        config["news_stride"] = news_stride
    return config


def _checked(root, cache, *, require_full=False):
    _vocabulary(root)
    model = Path(cache).resolve() / "G.carpa"
    meta = json.loads(model.with_name("manifest.json").read_text())
    stride = 1 if require_full else meta["config"].get("news_stride", 1)
    sparse = not require_full and meta["config"].get("sparse") == "ZWP1"
    if (
        meta["config"] != _config(root, news_stride=stride, sparse=sparse)
        or len(meta["ngrams"]) != ORDER
        or meta["sha256"] != _digest(model)
        or meta["projection"] != _digest(model.with_name("old.fst"))
    ):
        raise ValueError("Mismatched character LM, graph or training configuration")
    return model


def build(root, cache=DIRECTORY):
    """Compile from the local, hash-checked transcripts and News Crawl archives once."""
    root, cache = Path(root).resolve(), Path(cache).resolve()
    if (cache / "manifest.json").exists():
        return _checked(root, cache, require_full=True)
    vocab = _vocabulary(root)
    for year in kaldi_news.SOURCES:
        path = kaldi_news.DIRECTORY / f"news.{year}.zh.shuffled.deduped.gz"
        if not path.is_file():
            raise FileNotFoundError(path)
    cache.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=cache) as tmp:
        arpa = Path(tmp) / "G.arpa"
        model = Path(tmp) / "G.carpa"
        tables = _counts(kaldi_news._corpus(kaldi_news.DIRECTORY), vocab)
        meta = {"config": _config(root), "ngrams": [len(keys) for keys, _ in tables]}
        with arpa.open("w", encoding="ascii") as stream:
            _write(stream, tables, vocab)
        del tables
        kaldi_fusion._run(
            root,
            'arpa-to-const-arpa --bos-symbol="$1" --eos-symbol="$2" --unk-symbol="$3" "$4" "$5"',
            *(str(vocab[word]) for word in ("<s>", "</s>", "<unk>")),
            arpa,
            model,
        )
        old = Path(tmp) / "old.fst"
        kaldi_fusion._run(
            root, 'fstproject --project_type=output "$1" "$2"', root / OLD / "G.fst", old
        )
        meta["sha256"] = _digest(model)
        meta["projection"] = _digest(old)
        manifest = Path(tmp) / "manifest.json"
        manifest.write_text(json.dumps(meta, indent=2) + "\n")
        old.replace(cache / old.name)
        model.replace(cache / model.name)
        manifest.replace(cache / manifest.name)
    return cache / "G.carpa"


def _shards(directory):
    jobs = int((directory / "num_jobs").read_text())
    files = set(directory.glob("lat.*.gz"))
    if jobs < 1 or len(files) != jobs:
        raise ValueError("Lattice shards do not match num_jobs")
    shards = [directory / f"lat.{i + 1}.gz" for i in range(jobs)]
    if set(shards) != files:
        raise ValueError("Expected consecutively numbered lattice shards")
    return shards


def rescore(root, directory, output, cache=DIRECTORY):
    """Replace the dense G.fst on direct-graph shards. Write a new unscaled .ark."""
    root, directory, output = (Path(p).resolve() for p in (root, directory, output))
    if output.exists():
        raise FileExistsError(output)
    model = _checked(root, cache)
    labels = directory / "words.txt"
    if labels.exists() and labels.read_bytes() != (root / WORDS).read_bytes():
        raise ValueError("The lattices use a different vocabulary")
    shards = _shards(directory)
    with TemporaryDirectory(dir=output.parent) as tmp, TemporaryFile() as raw:
        for shard in shards:
            with gzip.open(shard) as src:
                before = raw.tell()
                shutil.copyfileobj(src, raw)
                if raw.tell() == before:
                    raise ValueError(f"Empty lattice shard {shard}")
        raw.seek(0)
        old, new = model.with_name("old.fst"), Path(tmp) / "output.ark"
        kaldi_fusion._run(
            root,
            'lattice-lmrescore --lm-scale=-1 ark:- "$1" ark:- | '
            'lattice-lmrescore-const-arpa --lm-scale=1 ark:- "$2" "$3"',
            old,
            model,
            f"ark:{new}",
            stdin=raw,
        )
        if not new.stat().st_size:
            raise ValueError("No rescored lattices")
        new.replace(output)
    return output


def _scale(root):
    """The compact speaker-adapted model needs a little more acoustic evidence."""
    return 15 if (root / "exp/sat/graph_direct/basis.mat").is_file() else 18


def decode(root, archive, lmwt=None, temperature=1.5):
    """Minimum Bayes risk decoding with the original direct-graph word IDs."""
    root = Path(root).resolve()
    if lmwt is None:
        lmwt = _scale(root)
    if not all(math.isfinite(x) and x > 0 for x in (lmwt, temperature)):
        raise ValueError("Expected positive finite LM weight and temperature")
    _vocabulary(root)
    with TemporaryDirectory() as tmp:
        ids = Path(tmp) / "ids"
        kaldi_fusion._run(
            root,
            'lattice-scale --acoustic-scale="$1" --lm-scale="$2" "$3" ark:- | '
            'lattice-mbr-decode ark:- "$4"',
            str(1 / (lmwt * temperature)),
            str(1 / temperature),
            f"ark:{Path(archive).resolve()}",
            f"ark,t:{ids}",
        )
        return kaldi_score.transcripts(root / WORDS, ids, characters=True)


def predict(root, split, cache=DIRECTORY):
    """Apply the same observable fMLLR gate to rescored first and final passes."""
    root = Path(root).resolve()
    active = kaldi_gate.by_utterance(root, split)
    result = {}
    with TemporaryDirectory() as tmp:
        for applied in set(active.values()):
            name = f"decode_direct_{split}" + ("" if applied else ".si")
            directory = root / "exp/sat" / name
            archive = rescore(root, directory, Path(tmp) / f"{name}.ark", cache)
            hyps = decode(root, archive)
            if hyps.keys() != active.keys():
                raise ValueError("Lattices do not match the utterance map")
            result.update({k: hyps[k] for k, used in active.items() if used == applied})
    return result


def _gated_index(root, split, work, cache):
    """Select each recording's scaled lattice before combining acoustic fits."""
    work.mkdir()
    active = {k.encode(): v for k, v in kaldi_gate.by_utterance(root, split).items()}
    output = work / "gated.scp"
    with output.open("wb") as selected:
        for applied in set(active.values()):
            name = f"decode_direct_{split}" + ("" if applied else ".si")
            directory = root / "exp/sat" / name
            archive = rescore(root, directory, work / f"{name}.ark", cache)
            index = work / f"{name}.scp"
            kaldi_fusion._run(
                root,
                'lattice-scale --acoustic-scale="$1" --lm-scale="$2" "$3" "$4"',
                str(1 / (_scale(root) * 1.5)),
                str(1 / 1.5),
                f"ark:{archive}",
                f"ark,scp:{work}/{name}.scaled.ark,{index}",
            )
            if kaldi_fusion._ordered_index(index) != active.keys():
                raise ValueError("Lattices do not match the utterance map")
            with index.open("rb") as source:
                for line in source:
                    if active[line.split(maxsplit=1)[0]] == applied:
                        selected.write(line)
    return f"scp:{output}", kaldi_fusion._ordered_index(output)


def blend(primary, secondary, split, cache=DIRECTORY):
    """Combine two Mandarin direct graphs with 2:1 posterior weights and one MBR decode."""
    primary, secondary = Path(primary).resolve(), Path(secondary).resolve()
    if (primary / WORDS).read_bytes() != (secondary / WORDS).read_bytes():
        raise ValueError("Acoustic fits have different vocabularies")
    words = kaldi_score._words(primary / WORDS)
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        # Preserve the development lattice order, including tie breaking.
        inputs = [
            _gated_index(secondary, split, work / "secondary", cache),
            _gated_index(primary, split, work / "primary", cache),
        ]
        return kaldi_fusion._decode_scaled(primary, work, inputs, (1 / 3, 2 / 3), words)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--cache", type=Path, default=DIRECTORY)
    args = parser.parse_args()
    print(build(args.root, args.cache))
