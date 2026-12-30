"""Measure English confirm lattice WER lower bounds using known transcripts.

Run python -m experiments.asr.kaldi_oracle after preparing both confirm
lattices with kaldi_variants evaluate expand --system wide --split confirm
--fourgram. For the deep fit use --system deep in both commands. Each
reference selects a single path solely to diagnose candidate coverage.
"""

import argparse
import gzip
import json
import subprocess
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from . import kaldi_score
from .kaldi_setup import BASE
from .speech import edits

SYSTEMS = ("wide", "deep")


def _distances(binary, folder, symbols, refs, ids, silent):
    jobs = int((folder / "num_jobs").read_text())
    if jobs < 1:
        raise ValueError("Expected at least one lattice shard")
    shards = (folder / f"lat.{i}.gz" for i in range(1, jobs + 1))
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        with (work / "refs").open("w", encoding="utf-8") as out:
            for key, words in refs.items():
                print(key, *(ids[word] for word in words), file=out)
        result = subprocess.run(
            [binary, f"--wildcard-symbols={silent}", "ark:-", "ark:refs", "ark,t:hyp", "ark,t:err"],
            input=b"".join(gzip.decompress(p.read_bytes()) for p in shards),
            cwd=work,
            check=True,
            capture_output=True,
        )
        expected = f"Scored {len(refs)} lattices, 0 not present in ref."
        hyp = kaldi_score.transcripts(symbols, work / "hyp")
        distances = kaldi_score._keyed(work / "err")
        if (
            expected.encode() not in result.stderr
            or refs.keys() != hyp.keys()
            or refs.keys() != distances.keys()
        ):
            raise ValueError("Incomplete or unexpected confirm lattice IDs")
        errors = {key: edits(words, hyp[key]) for key, words in refs.items()}
        if any(distances[key] != [str(n)] for key, n in errors.items()):
            raise ValueError("Kaldi oracle and word edit counts disagree")
        return errors


def diagnose(base=BASE, system="wide"):
    """Return aggregate counts only. Keep references and oracle paths out of the recipe."""
    if system not in SYSTEMS:
        raise ValueError("Expected wide or deep")
    base = Path(base).resolve()
    root = base / "variants/en" / system / "expand"
    sat = root / "exp/sat"
    symbols = sat / "graph_direct/words.txt"
    if symbols.read_bytes() != (root / "data/lang_fourgram/words.txt").read_bytes():
        raise ValueError("Incompatible word IDs")
    table = kaldi_score._words(symbols)
    vocab = {word: i for i, word in table.items() if word}
    if len(vocab) != sum(bool(word) for word in table.values()):
        raise ValueError("Ambiguous case-folded word IDs")
    silent = ":".join(str(i) for i, word in table.items() if i and not word)
    rows = kaldi_score._keyed(base / "en/data/confirm/text")
    if set(rows) != {f"confirm-en-{i:03d}-{i:06d}" for i in range(120)} or not all(rows.values()):
        raise ValueError("Expected the 120 English confirm references")
    refs = {key: [w.casefold() for w in row] for key, row in rows.items()}
    total = sum(map(len, refs.values()))
    oov = Counter(w for row in refs.values() for w in row if w not in vocab)
    # Reference-only IDs prevent a generic <unk> arc from matching an unseen word.
    ids = vocab | {w: i for i, w in enumerate(oov, start=max(table) + 1)}
    report = {
        "system": system,
        "split": "confirm",
        "utterances": len(refs),
        "words": total,
        "oov_tokens": oov.total(),
        "oov_types": len(oov),
        "oov_utterances": sum(any(w in oov for w in row) for row in refs.values()),
    }
    scores = {}
    for lm in ("direct", "fourgram"):
        folder = sat / f"decode_{lm}_confirm"
        scores[lm] = _distances(base / "env/bin/lattice-oracle", folder, symbols, refs, ids, silent)
        errors = sum(scores[lm].values())
        report[lm] = {
            "edits": errors,
            "oracle_wer": errors / total,
            "exact_paths": sum(n == 0 for n in scores[lm].values()),
        }
    report["changed_distances"] = sum(scores["direct"][k] != scores["fourgram"][k] for k in refs)
    return report


def compact(base, work):
    """Inspect fixed English confirm lattices after decoding, never during recognition."""
    from . import kaldi_full, kaldi_gate, kaldi_refresh, small_eval

    split = "confirm"
    stamp = json.loads((work / "decode.json").read_text())
    if (stamp.get("lang"), stamp.get("split"), stamp.get("protocol")) != ("en", split, None):
        raise ValueError("Only isolated English confirmation data is supported")
    data = BASE / "en/data/confirm"
    model = base.resolve() / small_eval.PRIMARY["en"]
    models = {"primary": model}
    jobs = stamp["nj"]
    inputs = small_eval._inputs(models, data, jobs)
    outputs = small_eval._outputs(work, models, split, jobs)
    if (
        inputs["files"] != stamp["files"]
        or outputs != stamp["results"]
        or small_eval._bases(models, False) != stamp.get("basis", {})
    ):
        raise ValueError("Changed model, features or lattices")
    with TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        root = scratch / small_eval.PRIMARY["en"]
        small_eval._stage(model, root, data, split)
        for name in ("data/lang_books", "data/lang_fourgram"):
            kaldi_refresh.link(model / name, root / name)
        name = "exp/sat/decode_direct_confirm"
        kaldi_refresh.link(work / "primary" / name, root / name)
        if not all(kaldi_gate.by_utterance(root, split).values()):
            raise ValueError("Some recordings used the first-pass fallback")
        kaldi_full.rescore(root, split, fourgram=True)
        kaldi_refresh.link(BASE / "env", scratch / "env")
        kaldi_refresh.link(data, scratch / "en/data/confirm")
        return {**diagnose(scratch, "deep"), "system": "compact"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--system", choices=SYSTEMS, default="wide")
    source.add_argument(
        "--compact",
        type=Path,
        nargs=2,
        metavar=("KALDI", "WORK"),
        help="Restored model and small_eval confirm workspace",
    )
    args = parser.parse_args(argv)
    report = compact(*args.compact) if args.compact else diagnose(system=args.system)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
