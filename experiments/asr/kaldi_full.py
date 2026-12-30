"""Rescore direct Kaldi lattices with ConstArpa, without an extra pruning beam.

The default LM is the OpenSLR 11 trigram pruned at 1e-7. For a separate
four-gram, first run python -m experiments.asr.kaldi_full_download, then
specify --fourgram both when building and when rescoring.
"""

import argparse
import re
import shutil
import subprocess
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory

from . import kaldi_fusion, kaldi_gate, kaldi_large
from .kaldi_setup import BASE
from .speech import CACHE

FOURGRAM = CACHE / "full_lm/4-gram.arpa.gz"


def english_root(base, system):
    """Use the graph whose symbol table matches this fit's four-gram archive."""
    if system == "tree":
        return Path(base) / "tree/en"
    if system not in ("scale", "wide", "deep"):
        raise ValueError("Unknown English acoustic system")
    return Path(base) / "variants/en" / ("" if system == "scale" else system) / "expand"


def single(root, split):
    """Read the four-gram SAT lattice without auxiliary models or extra speakers."""
    # Use the exact same archive conversion and cost scaling as the matched trials.
    root = Path(root).resolve()
    with kaldi_fusion.session(root, split) as engine:
        return engine.blend({kaldi_fusion.Source(root, "fourgram", 15): 1})


def gated(root, split, *, capture=None, capture_active=None):
    """Use the first-pass lattice if the speaker transform stayed at identity."""
    root = Path(root).resolve()
    # The small speaker-adapted model benefits from a less peaked posterior.
    # Apply the same temperature to acoustic and language costs before MBR.
    compact = (root / "exp/sat/graph_direct/basis.mat").is_file()
    temperature = 1.5 if compact else 1
    active = kaldi_gate.by_utterance(root, split)
    marker = root / "data/lang_fourgram/calibrate"
    mode = marker.read_text().strip() if marker.is_file() else None
    if mode is not None and (not compact or mode not in ("single", "fast")):
        raise ValueError("Invalid compact English calibration mode")
    result = {}
    with kaldi_fusion.session(root, split) as engine:
        for applied in sorted(set(active.values())):
            rescore(root, split, fourgram=True, first_pass=not applied)
            if applied and mode:
                # The calibrated pass decodes these lattices itself. Preserve
                # the original SI fallback for clips without speaker adaptation.
                result.update({k: [] for k, used in active.items() if used})
                continue
            source = kaldi_fusion.Source(root, "fourgram", 15, temperature, first_pass=not applied)
            # A small reward makes it slightly less costly to retain a short word.
            hyps = engine.blend({source: 1}, penalty=-0.25 if compact else 0)
            if hyps.keys() != active.keys():
                raise ValueError("Rescored English lattices do not match the utterance map")
            result.update({k: hyps[k] for k, used in active.items() if used == applied})
    if mode:
        from . import kaldi_calibration

        options = {"capture": capture} if capture is not None else {}
        if capture_active is not None:
            options["capture_active"] = capture_active
        return kaldi_calibration.rerank(root, split, result, fast=mode == "fast", **options)
    return result


# Source checksums published at https://www.openslr.org/resources/11/checksum.md5
CHECKSUMS = {
    "3-gram.pruned.1e-7.arpa.gz": "9a0f1325bcaf3a0f7b7be4be10823c2a",
    "3-gram.arpa.gz": "74cbb837e582378c26c602e1c8cbcb9c",
    "4-gram.arpa.gz": "6abdcd5b055bd482e4f9defe91d40408",
}


def _run(root, command, *args):
    script = "set -eo pipefail\nsource ./path.sh >&2\n" + command
    subprocess.run(["bash", "-c", script, "full", *args], cwd=root, check=True)


def _filter(archive, words, output):
    """Stream integer n-grams to disk so the Python process need not hold the LM."""
    tool = output.parent / "filter"
    source = Path(__file__).with_suffix(".cpp")
    subprocess.run(["c++", "-std=c++17", "-O3", source, "-o", tool], check=True)
    subprocess.run(
        [
            "bash",
            "-o",
            "pipefail",
            "-c",
            'gzip -dc "$1" | "$2" "$3" "$4"',
            "restrict",
            archive,
            tool,
            words,
            output,
        ],
        check=True,
    )


def verify_archive(archive):
    """Check the published OpenSLR training archive before deriving any tables."""
    with archive.open("rb") as stream:
        digest = file_digest(stream, "md5").hexdigest()
    if digest != CHECKSUMS.get(archive.name):
        raise ValueError("Unexpected OpenSLR 11 archive or checksum")
    return digest


def build(root=BASE / "en", archive=None, *, fourgram=False) -> Path:
    """Compile with the original word IDs, keeping trigrams and four-grams apart."""
    root = Path(root).resolve()
    if fourgram:
        archive = FOURGRAM if archive is None else Path(archive)
        if archive.name != FOURGRAM.name:
            raise ValueError("Expected 4-gram.arpa.gz with --fourgram")
        if not archive.is_file():
            raise FileNotFoundError("Run python -m experiments.asr.kaldi_full_download first")
    archive = kaldi_large.prepare() if archive is None else Path(archive).resolve()
    digest = verify_archive(archive)
    base = root / "data/lang"
    words = base / "words.txt"
    ids = dict(row.split() for row in words.read_text(encoding="utf-8").splitlines())
    if any(key not in ids for key in ("<s>", "</s>", "<unk>")):
        raise ValueError("Missing sentence or unknown word IDs")
    target = root / ("data/lang_fourgram" if archive.name == FOURGRAM.name else "data/lang_full")
    if not target.exists():
        shutil.copytree(base, target)
    if words.read_bytes() != (target / "words.txt").read_bytes():
        raise ValueError(f"Incompatible {target.name} word IDs")
    with TemporaryDirectory(dir=target) as tmp:
        arpa, model = Path(tmp) / "restricted.arpa", Path(tmp) / "G.carpa"
        _filter(archive, words, arpa)
        _run(
            root,
            'arpa-to-const-arpa "$@"',
            f"--bos-symbol={ids['<s>']}",
            f"--eos-symbol={ids['</s>']}",
            f"--unk-symbol={ids['<unk>']}",
            arpa,
            model,
        )
        if not model.stat().st_size:
            raise ValueError("Empty ConstArpa language model")
        model.replace(target / "G.carpa")
    (target / "source.md5").write_text(f"{digest}  {archive.name}\n", encoding="ascii")
    return target


# As in steps/lmrescore_const_arpa.sh, subtract the graph's original LM first.
# Current OpenFst renamed --project_output=true to --project_type=output.
def _rescore_script(*, aliases=False):
    # Apply pronunciations and exact word joins only after removing the old
    # grammar. The new four-gram must score the replacement sequence.
    alternatives = '\n    lattice-compose ark:- "$5" ark:- |' if aliases else ""
    return f"""
gzip -dc "$1" |
    lattice-lmrescore --lm-scale=-1.0 ark:- "$2" ark:- |{alternatives}
    lattice-lmrescore-const-arpa --lm-scale=1.0 ark:- "$3" ark:- |
    gzip -c > "$4"
"""


_RESCORE = _rescore_script()


def rescore(root, split, old_lang="books", *, fourgram=False, first_pass=False) -> Path:
    """Reweight every direct shard without accessing references or acoustic features."""
    if not all(re.fullmatch("[A-Za-z0-9_]+", part) for part in (split, old_lang)):
        raise ValueError("Expected simple split and old language model names")
    root = Path(root).resolve()
    base = root / "exp/sat"
    name = "fourgram" if fourgram else "full"
    if first_pass and not fourgram:
        raise ValueError("First-pass rescoring needs the fourgram model")
    suffix = f"{split}.si" if first_pass else split
    source, target = base / f"decode_direct_{suffix}", base / f"decode_{name}_{suffix}"
    old, new = root / f"data/lang_{old_lang}", root / f"data/lang_{name}"
    words = (base / "graph_direct/words.txt").read_bytes()
    if not words or any((folder / "words.txt").read_bytes() != words for folder in (old, new)):
        raise ValueError("Incompatible word IDs between direct graph and language models")
    jobs = int((source / "num_jobs").read_text())
    if jobs < 1:
        raise ValueError("Expected at least one lattice job")
    target.mkdir(exist_ok=True)
    aliases = new / "aliases.fst"
    extra = (aliases,) if fourgram and aliases.is_file() else ()
    script = _rescore_script(aliases=True) if extra else _RESCORE
    with TemporaryDirectory(dir=target) as tmp:
        projected = Path(tmp) / "old.fst"
        _run(root, 'fstproject --project_type=output "$1" "$2"', old / "G.fst", projected)
        for i in range(1, jobs + 1):
            name = f"lat.{i}.gz"
            _run(root, script, source / name, projected, new / "G.carpa", Path(tmp) / name, *extra)
        for i in range(1, jobs + 1):
            name = f"lat.{i}.gz"
            (Path(tmp) / name).replace(target / name)
        (target / "num_jobs").write_text(f"{jobs}\n", encoding="ascii")
    return target


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=BASE / "en")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--archive", type=Path, help="Local OpenSLR 11 .arpa.gz for building")
    mode.add_argument("--split", help="Rescore existing direct lattices. Omit to build the LM.")
    parser.add_argument("--fourgram", action="store_true", help="Use the separate four-gram model")
    parser.add_argument("--old-lang", default="books", help="Original direct graph LM suffix")
    args = parser.parse_args(argv)
    if args.split is None:
        print(build(args.root, args.archive, fourgram=args.fourgram))
    else:
        print(rescore(args.root, args.split, args.old_lang, fourgram=args.fourgram))


if __name__ == "__main__":
    main()
