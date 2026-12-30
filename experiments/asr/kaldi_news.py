"""Rerank Mandarin SAT hypotheses with bidirectional character n-grams.

Research data: WMT News Crawl (https://data.statmt.org/news-crawl/zh/).
See https://statmt.org/wmt20/translation-task.html and the WMT20 overview
(Barrault et al., https://aclanthology.org/2020.wmt-1.1/). Keep data local.
"""

import argparse
import gzip
import re
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import numpy as np

from . import kaldi_context, kaldi_gate, mandarin_text
from .speech import CACHE, tokens

DIRECTORY = CACHE / "kaldi_news"
SOURCES = {
    2011: "0353c1bf15a5ea4e2853d17f6a09ff01b75a7329ed124b74760664d279172f3d",
    2012: "1ea8311eba5679db2b777a951f753c5f6d43fa2f1a453ac2991063ff22ab8cd2",
    2013: "d4b150e09b595219fb55a9c84ef10f32f9faef1086ff5064065af36ab720cc1b",
}
INDEX = "joint-2011-2013-v1.npz"
ORDER = 4


def _archive(year, digest, folder):
    name = f"news.{year}.zh.shuffled.deduped.gz"
    path = folder / name
    if not path.exists():
        with urlopen(f"https://data.statmt.org/news-crawl/zh/{name}", timeout=90) as response:
            data = response.read(12_000_000)
        if sha256(data).hexdigest() != digest:
            raise ValueError(f"Unexpected News Crawl archive {year}")
        with TemporaryDirectory(dir=folder) as tmp:
            source = Path(tmp) / name
            source.write_bytes(data)
            source.replace(path)
    elif sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Changed News Crawl archive {year}")
    return path


def _corpus(folder, *, news_stride=1):
    """Count positions across the entire corpus, subsampling only news fragments."""
    if type(news_stride) is not int or news_stride < 0:
        raise ValueError("Expected a nonnegative news stride")
    sentences = mandarin_text.sentences()
    position = len(sentences)
    for text in sentences:
        yield "".join(tokens(text, "zh"))
    if not news_stride:
        return
    digits = str.maketrans("0123456789", "零一二三四五六七八九")
    for year, digest in SOURCES.items():
        archive = _archive(year, digest, folder)
        with gzip.open(archive, "rt", encoding="utf-8") as stream:
            for line in stream:
                for phrase in re.findall("[一-鿿0-9]{3,}", line):
                    if position % news_stride == 0:
                        yield phrase.translate(digits)
                    position += 1


def _grams(texts):
    # Each character uses 16 bits. A zero separates utterances and marks
    # characters outside the BMP. Padding also covers very short inputs.
    text = "\0".join(texts) + "\0" * ORDER
    letters = np.frombuffer(re.sub("[^\x00-\uffff]", "\0", text).encode("utf-16le"), "<u2")
    del text
    codes = letters.astype(np.uint64)
    valid = letters != 0
    for n in range(ORDER):
        if n:
            codes = (codes[:-1] << 16) + letters[n:]
            valid = valid[:-1] & (letters[n:] != 0)
        yield codes, valid


def build(cache=DIRECTORY):
    """Compile once from the pinned training split and 2011–2013 news."""
    cache = Path(cache)
    target = cache / INDEX
    if not target.exists():
        cache.mkdir(parents=True, exist_ok=True)
        arrays = []
        for codes, valid in _grams(_corpus(cache)):
            keys, counts = np.unique(codes[valid], return_counts=True)
            arrays.extend((keys, counts.astype(np.int32)))
        with TemporaryDirectory(dir=cache) as tmp:
            path = Path(tmp) / INDEX
            np.savez_compressed(path, *arrays)
            path.replace(target)
    return target


@lru_cache(maxsize=1)
def _load(path):
    with np.load(path) as archive:
        arrays = list(archive.values())
    return tuple(zip(arrays[::2], arrays[1::2], strict=True))


def _counts(codes, keys, counts):
    if not len(keys):
        return np.zeros(len(codes))
    pos = np.minimum(np.searchsorted(keys, codes), len(keys) - 1)
    return np.where(keys[pos] == codes, counts[pos], 0.0)


def _scores(table, texts):
    """Sum smoothed left and right log probabilities, centered for length."""
    if not texts:
        return np.empty(0)
    grams = _grams(texts)
    codes, _ = next(grams)
    keys, freq = table[0]
    prev = _counts(codes, keys, freq)
    known = prev > 0
    left = right = (prev + 1) / (freq.sum() + len(freq))
    for n, ((codes, _), entries) in enumerate(zip(grams, table[1:], strict=True), 1):
        # Counts are indexed by span start. Left contexts finish at the
        # predicted character and right contexts start immediately after it.
        count = np.pad(_counts(codes, *entries), (0, n))
        left = (np.roll(count, n) + 5 * left) / (np.roll(prev, n) + 5)
        right = (count + 5 * right) / (np.roll(prev, -1) + 5)
        prev = count
    starts = np.cumsum([0] + [len(t) + 1 for t in texts[:-1]])
    # Adding four nats per scored character reduces the bias toward deletions.
    gain = 0.5 * (np.log(left) + np.log(right)) + 4
    return np.add.reduceat(gain * known, starts)


def predict(root: Path, split: str, cache=DIRECTORY) -> dict[str, list[str]]:
    """Select one transcript per recording from existing lattices, entirely offline."""
    if not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*", split):
        raise ValueError("Expected a simple Kaldi split name")
    table = _load(Path(cache) / INDEX)
    root = Path(root)
    adapted = kaldi_gate.by_utterance(root, split)

    def candidates(part, graph, weight):
        paths = list(kaldi_context._paths(root, part, graph, str(1 / weight), weight))
        if {row[0] for row in paths} != adapted.keys():
            raise ValueError("Lattices do not match the utterance map")
        return paths

    paths = candidates(split, "words", 15)
    # Use the speaker-independent first pass where the estimated fMLLR
    # transform is identity. Compare both graphs with the same length prior.
    for active in set(adapted.values()):
        name = split if active else split + ".si"
        direct = candidates(name, "direct", 12)
        paths.extend(row for row in direct if adapted[row[0]] == active)
    best, result = {}, {}
    scores = _scores(table, [text for _, _, text, _ in paths])
    for (utt, cost, _, chars), gain in zip(paths, scores, strict=True):
        adjusted = cost - 0.25 * gain
        if utt not in best or adjusted < best[utt]:
            best[utt], result[utt] = adjusted, chars
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=DIRECTORY)
    print(build(parser.parse_args().cache))
