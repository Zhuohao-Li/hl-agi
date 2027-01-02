"""Transcribe one complete WAV with the prepared bilingual 9.36 MB model."""

import argparse
import re
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

if __package__:
    from .english import reweight
    from .search import environment, search
else:  # python -I path/to/mini (directory or zipapp)
    from english import reweight
    from search import environment, search

PACKAGE = "7ef249f9485a0b16b91b63bf5ff2740ec14f85dcab776d504cf39b95c7cbab50"


def adapted(text):
    """A short recording may leave its speaker transform at identity."""
    _, matrix = text.strip().split("[")
    if not matrix.endswith("]"):
        raise ValueError("Truncated speaker transform")
    values = np.array(matrix[:-1].split(), dtype=float).reshape(40, 41)
    if not np.isfinite(values).all():
        raise ValueError("Invalid speaker transform")
    return not np.array_equal(values, np.eye(40, 41))


def consensus(line, ids, revise):
    bins = []
    for part in re.findall(r"\[([^]]*)\]", line):
        fields = part.split()
        row = [(int(w), float(p)) for w, p in zip(fields[::2], fields[1::2], strict=True)]
        if not row or any(w < 0 or not 0 <= p <= 1 for w, p in row):
            raise ValueError("Invalid word posterior")
        bins.append(row)
    if [row[0][0] for row in bins if row[0][0]] != ids:
        raise ValueError("Posterior leaders disagree with decoded words")
    return revise(bins)


def rescore(cache, lang, shards, use_transform, work):
    """Replace the first-pass language model, then minimize expected edit risk."""

    def run(script, *args):
        subprocess.run(
            ["/bin/bash", "-eo", "pipefail", "-c", script, "rescore", *args],
            cwd=work,
            env=environment(cache),
            check=True,
            stderr=subprocess.PIPE,
        )

    en = lang == "en"
    model = cache / "kaldi" / ("variants/en/deep/expand" if en else "context/zh")
    table = model / "exp/sat/graph_direct/words.txt"
    words = {int(i): w.casefold() for w, i in map(str.split, table.read_text().splitlines())}
    if en:
        lm = model / "data/lang_fourgram"
        old = work / "old.fst"
        run('fstproject --project_type=output "$1" old.fst', model / "data/lang_books/G.fst")
    else:
        lm = cache / "asr/kaldi_charlm"
        old = lm / "old.fst"
    pipeline = """
        gzip -dc -- "${@:3}" |
        lattice-lmrescore --lm-scale=-1 ark:- "$1" ark:- |
        lattice-lmrescore-const-arpa --lm-scale=1 ark:- "$2" ark:-
    """.rstrip()
    if en:
        pipeline += """ | lattice-copy ark:- ark,t:- |
            lattice-add-penalty --word-ins-penalty=-0.25 ark:- ark:-
        """.rstrip()
    revise = None
    if en and use_transform:
        run(
            pipeline
            + """ | lattice-rmali ark:- ark:- |
            lattice-expand-ngram --n=4 ark:- ark,t:expanded""",
            old,
            lm / "G.carpa",
            *shards,
        )
        revise = reweight(lm, words, work / "expanded", work / "weighted")
    else:
        run(pipeline + " >weighted", old, lm / "G.carpa", *shards)

    # Divide both costs by 1.5 to soften the posterior before minimum Bayes risk decoding.
    run("""lattice-scale --acoustic-scale=0.04444444444444444 --lm-scale=0.6666666666666666 \
        ark:weighted ark:- | lattice-mbr-decode ark:- ark,t:ids ark:/dev/null ark,t:bins""")
    result = {}
    with (work / "ids").open() as labels, (work / "bins").open() as posterior:
        for line, row in zip(labels, posterior, strict=True):
            key, *tokens = line.split()
            if key in result or row.split(maxsplit=1)[0] != key:
                raise ValueError("Inconsistent decoder keys")
            ids = list(map(int, tokens))
            if revise:
                ids = consensus(row, ids, revise)
            result[key] = [
                words[i]
                for i in ids
                if words[i] not in {"<eps>", "<s>", "</s>", "<sil>", "!sil"}
                and not re.fullmatch(r"#\d+", words[i])
            ]
    return result


def transcribe(cache, lang, wav):
    cache = Path(cache).resolve()
    flags = (cache / ".ready").read_text().split()
    if flags[:5] != [PACKAGE, "en", "zh", "single-zh", "native"]:
        raise ValueError("Expected the prepared bilingual 9,362,913-byte release")
    with TemporaryDirectory() as temp:
        work = Path(temp)
        folder = search(cache, lang, Path(wav).resolve(strict=True), work)
        transform = subprocess.run(
            ["copy-matrix", "ark:trans.1", "ark,t:-"],
            cwd=folder,
            env=environment(cache),
            check=True,
            capture_output=True,
        )
        use_transform = adapted(transform.stdout.decode())
        if not use_transform:
            folder = folder.with_suffix(".si")
        rows = rescore(cache, lang, [folder / "lat.1.gz"], use_transform, work)
        if set(rows) != {"speaker-000001"}:
            raise ValueError("Expected one transcription")
        return (" " if lang == "en" else "").join(rows["speaker-000001"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache", type=Path)
    cli.add_argument("lang", choices=("en", "zh"))
    cli.add_argument("wav", type=Path)
    try:
        print(transcribe(**vars(cli.parse_args())))
    except subprocess.CalledProcessError as error:
        sys.exit(error.stderr.decode(errors="replace") or str(error))
