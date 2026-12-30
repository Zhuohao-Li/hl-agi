"""Combine word or character posteriors before minimum-risk decoding."""

import math
import re
import shlex
import shutil
import subprocess
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory, TemporaryFile

from .kaldi_score import _words

# Acoustic model directory, word IDs, inverse acoustic scale, posterior temperature.
_SYSTEMS = {
    "books": ("sat", "data/lang_books/words.txt", 12, 1.5),
    "direct": ("sat", "exp/sat/graph_direct/words.txt", 12, 1),
    "large_direct": ("sat", "data/lang_large/words.txt", 12, 1),
    "full": ("sat", "data/lang_full/words.txt", 12, 1),
    "fourgram": ("sat", "data/lang_fourgram/words.txt", 12, 1),
    "vox": ("vox", "exp/vox/graph_vox/words.txt", 9, 1),
    "adapt": ("vox", "exp/vox/graph_adapt/words.txt", 9, 1),
}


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


def _archive(root, directory, codes, target):
    jobs = int((directory / "num_jobs").read_text())
    if jobs < 1:
        raise ValueError("Expected at least one lattice job")
    shards = [directory / f"lat.{i}.gz" for i in range(1, jobs + 1)]
    with TemporaryFile() as raw, target.open("wb") as mapped:
        _run(root, 'gzip -dc -- "$@" | lattice-copy ark:- ark,t:-', *shards, stdout=raw)
        raw.seek(0)
        _remap(raw, mapped, codes)


def _check_combination(log, utterances, systems):
    # Kaldi can skip a secondary lattice while returning success and every output key.
    processed = produced = None
    for line in log:
        if "Could not normalize lattice" in line or "No lattice found for utterance" in line:
            raise ValueError(f"lattice-combine skipped an input: {line.strip()}")
        match = re.search(
            r"Processed (\d+) utterances: with a total of (\d+) lattices across (\d+) different systems",
            line,
        )
        if match:
            processed = tuple(map(int, match.groups()))
        match = re.search(
            r"Produced output for (\d+) utterances; (\d+) total missing lattices and "
            r"(\d+) total lattices had errors",
            line,
        )
        if match:
            produced = tuple(map(int, match.groups()))
    if produced is None or processed is None:
        raise ValueError("Missing lattice-combine summary")
    output, missing, failed = produced
    if produced != (utterances, 0, 0) or processed != (utterances, utterances * systems, systems):
        raise ValueError(
            f"Incomplete lattice-combine for {utterances} utterances and {systems} systems: "
            f"{processed[1]} inputs, {output} outputs, {missing} missing, {failed} failed"
        )


@dataclass(frozen=True)
class Source:
    """One graph, acoustic fit and optional calibration for posterior averaging."""

    root: Path
    graph: str
    lmwt: float | None = None
    temperature: float | None = None
    first_pass: bool = False

    def __post_init__(self):
        if self.graph not in _SYSTEMS:
            raise ValueError("Unknown graph")
        if self.first_pass and self.graph not in ("direct", "fourgram"):
            raise ValueError("Only direct and fourgram decoding expose first-pass lattices")
        for value in (self.lmwt, self.temperature):
            if value is not None and not (math.isfinite(value) and value > 0):
                raise ValueError("Expected a positive finite scale")


def fourgram_sources(root):
    """Calibrated English book lattice plus both independent VoxForge passes."""
    return {Source(root, "fourgram", 18): 2, Source(root, "vox"): 1, Source(root, "adapt"): 1}


def _decode_scaled(root, work, inputs, weights, words, *, posteriors=None):
    """Blend scaled, sorted SCPs with shared word IDs and verify every contribution."""
    if not inputs or len(inputs) != len(weights):
        raise ValueError("Expected one weight per lattice system")
    keys = inputs[0][1]
    if any(other != keys for _, other in inputs):
        raise ValueError("Lattice systems contain different utterance IDs")
    # Optional statistics use the same word IDs as the supplied archives.
    extra = "" if posteriors is None else " ark:/dev/null " + shlex.quote(f"ark,t:{posteriors}")
    if len(inputs) == 1:
        command = 'lattice-mbr-decode "$1" ark,t:-' + extra
        result = _run(root, command, inputs[0][0], stdout=subprocess.PIPE)
    else:
        # Isolate combine's diagnostics from the concurrent MBR process. Keep
        # the log on disk and relay it even when the pipeline itself fails.
        command = (
            "weights=$1; log=$2; shift 2; "
            'lattice-combine --lat-weights="$weights" "$@" ark:- 2>"$log" | '
            "lattice-mbr-decode ark:- ark,t:-" + extra
        )
        ratios = ":".join(map(str, weights))
        with NamedTemporaryFile("r", dir=work, errors="replace") as log:
            args = [ratios, log.name, *(path for path, _ in inputs)]
            try:
                result = _run(root, command, *args, stdout=subprocess.PIPE)
            finally:
                shutil.copyfileobj(log, sys.stderr)
            log.seek(0)
            _check_combination(log, len(keys), len(inputs))
    remaining = keys.copy()
    output = {}
    for line in result.stdout.splitlines():
        key, *ids = line.split()
        if key not in remaining:
            raise ValueError(f"Unexpected or duplicate MBR output key {key!r}")
        remaining.remove(key)
        output[key.decode()] = [word for i in ids if (word := words[int(i)])]
    if remaining:
        raise ValueError("Incomplete MBR output")
    return output


class _Session:
    def __init__(self, root, split, work):
        self.root = root
        self.split = split
        self.work = work
        self.vocabulary = {"": 0}
        self.archives = {}
        self.scaled = {}

    def _prepare(self, source, penalty):
        if isinstance(source, str):
            source = Source(self.root, source)
        if (source, penalty) in self.scaled:
            return self.scaled[source, penalty]
        root, name = source.root, source.graph
        decode = f"decode_{name}_{self.split}" + (".si" if source.first_pass else "")
        key = root, decode
        model, symbols, lmwt, temp = _SYSTEMS[name]
        lmwt = source.lmwt or lmwt
        temp = source.temperature or temp
        if key not in self.archives:
            table = _words(root / symbols)
            vocab = self.vocabulary
            codes = {i: vocab.setdefault(w, len(vocab)) for i, w in sorted(table.items())}
            directory = root / "exp" / model / decode
            archive = self.work / f"source-{len(self.archives)}.txt"
            _archive(root, directory, codes, archive)
            self.archives[key] = archive
        # Charge word insertions before scaling the posterior temperature.
        index = self.work / f"scaled-{len(self.scaled)}.scp"
        _run(
            self.root,
            'lattice-add-penalty --word-ins-penalty="$1" "ark:$2" ark:- | '
            'lattice-scale --acoustic-scale="$3" --lm-scale="$4" ark:- "ark,scp:$5,$6"',
            str(penalty),
            self.archives[key],
            str(1 / (lmwt * temp)),
            str(1 / temp),
            index.with_suffix(".ark"),
            index,
        )
        self.scaled[source, penalty] = (f"scp:{index}", _ordered_index(index))
        return self.scaled[source, penalty]

    def blend(self, sources: dict[Source, float], penalty=0):
        """Combine independently normalized lattices from one or more acoustic fits."""
        total = sum(sources.values())
        if not math.isfinite(total) or total <= 0 or any(w < 0 for w in sources.values()):
            raise ValueError("Expected nonnegative weights with finite positive sum")
        if not math.isfinite(penalty):
            raise ValueError("Expected finite word insertion penalty")
        return self._combine([(s, w / total) for s, w in sources.items()], penalty)

    def _combine(self, sources, penalty):
        active = [(name, w) for name, w in sources if w]
        inputs = [self._prepare(name, penalty) for name, _ in active]
        words = {i: w for w, i in self.vocabulary.items()}
        return _decode_scaled(self.root, self.work, inputs, [w for _, w in active], words)

    def predict(self, *, large=False, adapted=False):
        sat = "large_direct" if large else "books"
        vox = "adapt" if adapted else "vox"
        return self._combine([(sat, 0.4), (vox, 0.6)], 0)

    def mix(self, *, primary="large_direct", weight=0.5, penalty=-1.5):
        if primary not in ("large_direct", "full", "fourgram", "direct"):
            raise ValueError("Expected large_direct, full, fourgram or direct")
        if not 0 <= weight <= 1 or not math.isfinite(penalty):
            raise ValueError("Expected a weight in [0, 1] and a finite insertion penalty")
        secondary = (1 - weight) / 2
        return self._combine([(primary, weight), ("vox", secondary), ("adapt", secondary)], penalty)


@contextmanager
def session(root: Path, split: str):
    """Reuse prepared archives across predict() or mix() calls in one comparison."""
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", split):
        raise ValueError("Invalid split name")
    with TemporaryDirectory() as tmp:
        yield _Session(Path(root).resolve(), split, Path(tmp))


def predict(root: Path, split: str, *, large=False, adapted=False) -> dict[str, list[str]]:
    """Run the original two-stream recognizer on existing lattices."""
    with session(root, split) as fusion:
        return fusion.predict(large=large, adapted=adapted)


def mix(
    root: Path, split: str, *, primary="large_direct", weight=0.5, penalty=-1.5
) -> dict[str, list[str]]:
    """Give the primary model its weight and split the rest between VoxForge passes."""
    with session(root, split) as fusion:
        return fusion.mix(primary=primary, weight=weight, penalty=penalty)
