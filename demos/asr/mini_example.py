"""Inspect one raw WAV before and after mini language rescoring.

This demonstration uses the same newly generated candidate lattice for both views.
It never reads the test transcriptions or an evaluation workspace.
"""

import argparse
import gzip
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.asr.mini.__main__ import PACKAGE, adapted, rescore
from experiments.asr.mini.search import environment, search


def compare(cache, lang, wav):
    cache = cache.resolve()
    if (cache / ".ready").read_text().split()[0] != PACKAGE:
        raise ValueError("Use the original bilingual model cache")
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        folder = search(cache, lang, wav.resolve(strict=True), work)
        env = environment(cache)
        matrix = subprocess.check_output(
            ["copy-matrix", "ark:trans.1", "ark,t:-"], text=True, cwd=folder, env=env
        )
        active = adapted(matrix)
        if not active:
            folder = folder.with_suffix(".si")
        shard = folder / "lat.1.gz"
        # Expose a single best path before replacing the search language model.
        # The recognizer itself keeps the whole lattice for minimum-risk decoding.
        labels = (
            subprocess.check_output(
                ["lattice-best-path", f"--acoustic-scale={1 / 15}", "ark:-", "ark,t:-"],
                input=gzip.decompress(shard.read_bytes()),
                cwd=work,
                env=env,
            )
            .decode()
            .split()
        )
        vocab = folder.parent / "graph_direct/words.txt"
        words = {i: word.casefold() for word, i in map(str.split, vocab.read_text().splitlines())}
        final = rescore(cache, lang, [shard], active, work)
        if labels[:1] != ["speaker-000001"] or set(final) != set(labels[:1]):
            raise ValueError("Expected one candidate and one final transcription")
        join = (" " if lang == "en" else "").join
        return {
            "candidate": join(words[i] for i in labels[1:]),
            "final": join(final[labels[0]]),
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("lang", choices=("en", "zh"))
    parser.add_argument("wav", type=Path)
    print(json.dumps(compare(**vars(parser.parse_args())), ensure_ascii=False))
