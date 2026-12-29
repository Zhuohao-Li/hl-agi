"""Combine English books and vox lattice posteriors before minimum-risk decoding."""

import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile

from .kaldi_score import _words


def _systems(large, adapted):
    # The larger trigram is used after first-pass decoding with the books graph.
    # Its sharper posterior worked better on dev without temperature smoothing.
    sat = "large_direct" if large else "books"
    lm = "large" if large else "books"
    vox = "adapt" if adapted else "vox"
    return (
        (f"exp/sat/decode_{sat}_", f"data/lang_{lm}/words.txt", 12, 1 if large else 1.5),
        (f"exp/vox/decode_{vox}_", f"exp/vox/graph_{vox}/words.txt", 9, 1),
    )


def _run(root, command, *args, **streams):
    script = "source ./path.sh >&2 || exit 1\nset -o pipefail\n" + command
    return subprocess.run(["bash", "-c", script, "fusion", *args], cwd=root, check=True, **streams)


def _remap(source, output, codes):
    """Rewrite only word labels in compact lattices, preserving alignments and costs."""
    for line in source:
        fields = line.split()
        # Headers and final states have at most two fields. Arc weights are optional.
        if len(fields) in (3, 4):
            word = int(fields[2])
            if word not in codes:
                raise ValueError(f"Unknown graph word ID {word}")
            fields[2] = str(codes[word]).encode()
            line = b"\t".join(fields) + b"\n"
        output.write(line)


def _ordered_index(path):
    # Align by utterance key, never by job number or input order.
    index = {}
    for line in path.read_bytes().splitlines(keepends=True):
        key = line.split(maxsplit=1)[0]
        if key in index:
            raise ValueError(f"Duplicate lattice key {key!r}")
        index[key] = line
    if not index:
        raise ValueError("Empty lattice archive")
    path.write_bytes(b"".join(index[key] for key in sorted(index)))
    return set(index)


def _prepare(root, directory, codes, lmwt, temperature, index):
    jobs = int((directory / "num_jobs").read_text())
    if jobs < 1:
        raise ValueError("Expected at least one lattice job")
    shards = [directory / f"lat.{i}.gz" for i in range(1, jobs + 1)]
    with TemporaryFile() as raw, TemporaryFile() as mapped:
        _run(root, 'gzip -dc -- "$@" | lattice-copy ark:- ark,t:-', *shards, stdout=raw)
        raw.seek(0)
        _remap(raw, mapped, codes)
        mapped.seek(0)
        _run(
            root,
            'lattice-scale --acoustic-scale="$1" --lm-scale="$2" ark:- "ark,scp:$3,$4"',
            str(1 / (lmwt * temperature)),
            str(1 / temperature),
            index.with_suffix(".ark"),
            index,
            stdin=mapped,
        )
    return _ordered_index(index)


def predict(root: Path, split: str, *, large=False, adapted=False) -> dict[str, list[str]]:
    """Return one word sequence per Kaldi ID using only graphs and decoded lattices."""
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", split):
        raise ValueError("Invalid split name")
    root = Path(root).resolve()
    vocabulary = {"": 0}
    with TemporaryDirectory() as tmp:
        indices = [Path(tmp) / name for name in ("books.scp", "vox.scp")]
        keys = []
        for (prefix, symbols, lmwt, temp), index in zip(
            _systems(large, adapted), indices, strict=True
        ):
            table = _words(root / symbols)
            codes = {i: vocabulary.setdefault(w, len(vocabulary)) for i, w in sorted(table.items())}
            keys.append(_prepare(root, root / (prefix + split), codes, lmwt, temp, index))
        if keys[0] != keys[1]:
            raise ValueError("Lattice systems contain different utterance IDs")
        # lattice-combine normalizes the total path mass of each lattice before union.
        result = _run(
            root,
            'lattice-combine --lat-weights=0.4:0.6 "scp:$1" "scp:$2" ark:- | '
            "lattice-mbr-decode ark:- ark,t:-",
            *indices,
            stdout=subprocess.PIPE,
        )

    words = {i: w for w, i in vocabulary.items()}
    output = {}
    for line in result.stdout.splitlines():
        key, *ids = line.split()
        if key not in keys[0]:
            raise ValueError(f"Unexpected or duplicate MBR output key {key!r}")
        keys[0].remove(key)
        output[key.decode()] = [words[int(i)] for i in ids if int(i)]
    if keys[0]:
        raise ValueError("Incomplete MBR output")
    return output
