"""Compare English SAT decoding with more readings or more words, one change at a time.

Run coverage for the OOV counts. For each variant run graph once, then decode
and rescore. The latter compares the OpenSLR 11 1e-7 trigram alone and with
the two unchanged VoxForge passes at the existing kaldi_scaled settings.
Control copies the scale SAT graph. Multi keeps its word list, and expand
keeps a single reading per word while adding 10,000 OpenSLR 11 unigrams.

Reuse a prepared graph and its ConstArpa with a compatible acoustic fit:
python -m experiments.asr.kaldi_variants evaluate expand --system scale --split confirm

For a new deep/en tree, build HCLG once from the expanded language directory:
python -m experiments.asr.kaldi_variants graph expand --system deep
python -m experiments.asr.kaldi_variants evaluate expand --system deep --split dev
"""

import argparse
import fcntl
import gzip
import re
import shutil
import subprocess
from collections import defaultdict
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory

from . import (
    arpa,
    kaldi_decode,
    kaldi_full,
    kaldi_fusion,
    kaldi_recipe,
    kaldi_refresh,
    kaldi_scale_decode,
    kaldi_scaled,
    kaldi_score,
    kaldi_setup,
    kaldi_tree,
    pronounce,
)

SPLITS = ("dev", "validation")
EVALUATION = (*SPLITS, "confirm")
SYSTEMS = ("scale", "wide", "deep")
VARIANTS = ("control", "multi", "expand")
FIXED = ("tree", "final.mat", "splice_opts", "cmvn_opts", "phones.txt")
MODELS = ("final.mdl", "final.alimdl")


def readings(lines, phones):
    """Keep CMUdict order, folding stress and discarding unsupported phones."""
    result = defaultdict(list)
    for row in lines:
        fields = row.partition("#")[0].lower().split()
        if len(fields) < 2:
            continue
        word = re.sub(r"\(\d+\)$", "", fields[0])
        sequence = [p.upper().rstrip("012") for p in fields[1:]]
        if not re.fullmatch(r"[a-z]+(?:'[a-z]+)*", word) or not phones.issuperset(sequence):
            continue
        value = " ".join(sequence)
        if value not in result[word]:
            result[word].append(value)
    return result


def unigrams(lines):
    lines = iter(lines)
    scores = {}
    for line in lines:
        if line.strip() == "\\1-grams:":
            break
    for line in lines:
        if line.startswith("\\"):
            break
        if line.strip():
            score, word, *_ = line.lower().split()
            scores[word] = float(score)
    if not scores:
        raise ValueError("Missing unigram scores")
    return scores


def sources(base):
    source = base / "en/data/local/dict"
    original = {}
    for line in (source / "lexicon.txt").read_text().splitlines():
        word, sequence = line.split(maxsplit=1)
        if word in original:
            raise ValueError("Expected one seed reading per word")
        original[word] = sequence
    phones = set((source / "nonsilence_phones.txt").read_text().split())
    cmu = readings(pronounce._dictionary("en").splitlines(), phones)
    with gzip.open(arpa.prepare(), "rt") as file:
        return original, cmu, unigrams(file)


def lexicon(original, cmu, scores, *, multi=False, extra=0):
    """Choose new words using only the training LM. Always preserve the SAT reading."""
    result = {w: [p] for w, p in original.items()}
    if extra:
        eligible = (cmu.keys() & scores.keys()) - original.keys()
        for word in sorted(eligible, key=lambda w: (-scores[w], w))[:extra]:
            result[word] = [cmu[word][0]]
    if multi:
        for word, paths in result.items():
            paths.extend(p for p in cmu.get(word, ()) if p != paths[0])
    return result


def write_dictionary(source, target, lex):
    target.mkdir(parents=True)
    for name in ("silence_phones", "optional_silence", "nonsilence_phones", "extra_questions"):
        shutil.copyfile(source / f"{name}.txt", target / f"{name}.txt")
    with (target / "lexicon.txt").open("w") as plain, (target / "lexiconp.txt").open("w") as prob:
        for word, paths in sorted(lex.items()):
            for i, path in enumerate(paths):
                weight = 1.0 if len(paths) == 1 else (0.75 if i == 0 else 0.25 / (len(paths) - 1))
                print(word, path, file=plain)
                print(word, weight, path, file=prob)


def coverage(base):
    original, cmu, scores = sources(base)
    for multi, extra in ((False, 0), (True, 0), (False, 10000), (False, 30000)):
        lex = lexicon(original, cmu, scores, multi=multi, extra=extra)
        active = lex.keys() & scores.keys()
        varied = {w for w in active if len(lex[w]) > 1}
        for split in SPLITS:
            lines = (base / "en/data" / split / "text").read_text().splitlines()
            words = [w for row in lines for w in row.split()[1:]]
            missing = sum(w not in active for w in words)
            affected = sum(w in varied for w in words)
            print(
                f"{multi=} {extra=} words={len(lex)} active={len(active)} varied={len(varied)} "
                f"{split} OOV={missing}/{len(words)} multi_tokens={affected}"
            )


def check_phones(source, target):
    # Extra homophones can change the number of trailing FST disambiguation symbols.
    def symbols(folder):
        lines = (folder / "phones.txt").read_text().splitlines()
        return [row for row in lines if not row.startswith("#")]

    if (
        symbols(source) != symbols(target)
        or (source / "topo").read_bytes() != (target / "topo").read_bytes()
    ):
        raise ValueError("Acoustic phone IDs or topology changed")


def workspace(base, variant):
    if variant not in VARIANTS:
        raise ValueError("Unknown lexicon variant")
    root = base / "variants/en" / variant
    if root.resolve() != root:
        raise ValueError("Refusing a symlinked workspace")
    return root


def manifest(trained):
    stamp = (trained / "train.sha256").read_text()
    if not stamp.strip() or (trained / "exp/sat/.complete").read_text() != stamp:
        raise ValueError("Mismatched SAT training manifest")
    return stamp


def copy_model(base, trained, root):
    sat = trained / "exp/sat"
    stamp = manifest(trained)
    root.mkdir(parents=True)
    kaldi_setup.configure(root, "en", base / "source", base / "env/bin")
    model = root / "exp/sat"
    model.mkdir(parents=True)
    for name in (*FIXED, *MODELS):
        shutil.copyfile(sat / name, model / name)
    (model / ".complete").write_text(stamp)
    (root / "train.sha256").write_text(stamp)


def graph(base, variant, system="scale"):
    if system == "deep":
        return deep_graph(base, variant)
    if system != "scale":
        raise ValueError("Build graphs for scale or deep only")
    root = workspace(base, variant)
    trained = base / "scale/en"
    copy_model(base, trained, root)
    if variant == "control":
        shutil.copytree(trained / "exp/sat/graph_direct", root / "exp/sat/graph_direct")
        return
    lex = lexicon(
        *sources(base), multi=variant == "multi", extra=10000 if variant == "expand" else 0
    )
    write_dictionary(base / "en/data/local/dict", root / "data/local/dict", lex)
    kaldi_recipe.dictionary(root, "en")
    check_phones(trained / "data/lang", root / "data/lang")
    kaldi_recipe.run(
        root, "utils/lang/check_phones_compatible.sh", "exp/sat/phones.txt", "data/lang/phones.txt"
    )
    kaldi_recipe.grammar(root, "en", "books")
    if variant == "multi":
        for name in ("words.txt", "G.fst"):
            if (root / "data/lang_books" / name).read_bytes() != (
                trained / "data/lang_books" / name
            ).read_bytes():
                raise ValueError(f"Multi changed {name}")
    kaldi_recipe.run(root, "utils/mkgraph.sh", "data/lang_books", "exp/sat", "exp/sat/graph_direct")


def report(system, split, rows):
    total, errors = sum(r[1] for r in rows), sum(r[3] for r in rows)
    print(f"{system} {split} WER={errors}/{total} ({errors / total:.2%})", flush=True)


def direct(root, data, split, nj):
    kaldi_scale_decode.inputs(data, root / "data" / split)
    jobs = min(nj, len(kaldi_scale_decode.keys(data / "spk2utt")))
    return kaldi_decode.decode(root, "sat", "direct", split, sat=True, nj=jobs)


def decode(base, variant, nj):
    root = workspace(base, variant)
    if nj < 1 or not (root / "exp/sat/graph_direct/HCLG.fst").is_file():
        raise ValueError("Expected a built graph and positive job count")
    for split in SPLITS:
        data = base / "en/data" / split
        hyp = direct(root, data, split, nj)
        report(variant, split, kaldi_score.read(data, root / "exp/sat/graph_direct/words.txt", hyp))


def paired(base, root, label, split, *, fourgram=False):
    for name in ("vox", "adapt"):
        for item in (f"graph_{name}", f"decode_{name}_{split}"):
            kaldi_refresh.link(base / "en/exp/vox" / item, root / "exp/vox" / item)
    kaldi_full.rescore(root, split, fourgram=fourgram)
    lm = "fourgram" if fourgram else "full"
    main = kaldi_fusion.Source(root, lm, 18)
    with kaldi_fusion.session(root, split) as engine:
        single = engine.blend({main: 1})
        if fourgram:
            fused = engine.blend(kaldi_fusion.fourgram_sources(root))
        else:
            fused = kaldi_scaled.predict(root, split, "en")
    data = base / "en/data" / split
    before, after = (kaldi_score.compare(data, hyps) for hyps in (single, fused))
    report(f"{label} {lm}18", split, before)
    report(f"{label} scaled", split, after)
    delta = [b[3] - a[3] for a, b in zip(before, after, strict=True)]
    print(
        f"{label} {split} paired={len(delta)} better={sum(d < 0 for d in delta)} "
        f"same={delta.count(0)} worse={sum(d > 0 for d in delta)}"
    )


def rescore(base, variant):
    root = workspace(base, variant)
    if not (root / "exp/sat/graph_direct/HCLG.fst").is_file():
        raise ValueError("Expected a built graph")
    if variant == "control":
        for name in ("lang", "lang_books"):
            kaldi_refresh.link(base / "scale/en/data" / name, root / "data" / name)
    # Build a private ConstArpa. Expansion changes the IDs even for old words.
    kaldi_full.build(root)
    for split in SPLITS:
        paired(base, root, variant, split)


def transitions(base, model):
    # Read the models themselves rather than trusting cached transition dumps.
    return subprocess.run(
        [base / "env/bin/copy-transition-model", "--binary=true", model, "-"],
        stdout=subprocess.PIPE,
        check=True,
    ).stdout


def const_arpa(source, root, fourgram):
    language = "lang_fourgram" if fourgram else "lang_full"
    archive = kaldi_full.FOURGRAM.name if fourgram else "3-gram.pruned.1e-7.arpa.gz"
    folder = source / "data" / language
    stamp = (folder / "source.md5").read_text().split()
    if stamp != [kaldi_full.CHECKSUMS[archive], archive]:
        raise ValueError("Unexpected ConstArpa training archive")
    if (folder / "words.txt").read_bytes() != (root / "data/lang_books/words.txt").read_bytes():
        raise ValueError("Incompatible ConstArpa word IDs")
    kaldi_refresh.link(folder, root / "data" / language)


def output(source, system):
    if system not in SYSTEMS:
        raise ValueError("Expected scale, wide or deep")
    if system == "deep" and source.name != "expand":
        raise ValueError("The deep tree requires the expanded lexicon")
    root = source.parent / system / source.name
    if root.resolve() != root:
        raise ValueError("Refusing a symlinked evaluation workspace")
    return root


def graph_digest(root):
    path = root / "exp/sat/graph_direct/HCLG.fst"
    if path.resolve() != path or not path.stat().st_size:
        raise ValueError("Expected a private, nonempty HCLG")
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def deep_graph(base, variant):
    """Compile a new HCLG without sharing mkgraph's writable language caches."""
    source, trained = workspace(base, variant), base / "deep/en"
    root = output(source, "deep")
    check_phones(trained / "data/lang", source / "data/lang_books")
    root.parent.mkdir(parents=True, exist_ok=True)
    with (base / ".tree-graph.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if root.exists():
            raise FileExistsError(root)
        with TemporaryDirectory(dir=root.parent) as tmp:
            stage = Path(tmp) / "build"
            copy_model(base, trained, stage)
            shutil.copytree(
                source / "data/lang_books",
                stage / "data/lang_books",
                ignore=shutil.ignore_patterns("tmp"),
            )
            for fourgram, name in ((False, "lang_full"), (True, "lang_fourgram")):
                if (source / "data" / name / "source.md5").exists():
                    const_arpa(source, stage, fourgram)
            kaldi_tree.graph(stage, "en")
            (stage / "HCLG.sha256").write_text(graph_digest(stage))
            stage.rename(root)
    # path.sh contains absolute utility paths and must follow the staged rename.
    kaldi_setup.configure(root, "en", base / "source", base / "env/bin")
    return root


def transfer(base, variant, system, *, fourgram=False):
    """Share HCLG only when the tree, model transitions and feature settings agree."""
    source = workspace(base, variant)
    root = output(source, system)
    trained = base / system / "en"
    stamp = manifest(trained)
    sat = trained / "exp/sat"
    if system == "deep":
        if stamp != manifest(root) or graph_digest(root) != (root / "HCLG.sha256").read_text():
            raise ValueError("Mismatched deep graph or training manifest")
        for name in (*FIXED, *MODELS):
            if (root / "exp/sat" / name).read_bytes() != (sat / name).read_bytes():
                raise ValueError(f"Deep acoustic fit changed: {name}")
        const_arpa(source, root, fourgram)
        return root
    seed = source / "exp/sat"
    if (seed / ".complete").read_text() != manifest(base / "scale/en"):
        raise ValueError("Mismatched graph training manifest")
    check_phones(trained / "data/lang", source / "data/lang")
    for name in FIXED:
        if (seed / name).read_bytes() != (sat / name).read_bytes():
            raise ValueError(f"Incompatible {name}")
    expected = transitions(base, seed / "final.mdl")
    if not expected or any(transitions(base, sat / m) != expected for m in MODELS):
        raise ValueError("Incompatible transition model")
    kaldi_setup.configure(root, "en", base / "source", base / "env/bin")
    kaldi_refresh.link(trained / "train.sha256", root / "train.sha256")
    for name in (*FIXED, *MODELS, ".complete"):
        kaldi_refresh.link(sat / name, root / "exp/sat" / name)
    kaldi_refresh.link(seed / "graph_direct", root / "exp/sat/graph_direct")
    kaldi_refresh.link(source / "data/lang_books", root / "data/lang_books")
    const_arpa(source, root, fourgram)
    return root


def evaluate(base, variant, system, split, nj, *, fourgram=False, both=False):
    if split not in EVALUATION or nj < 1:
        raise ValueError("Expected dev, validation or confirm and a positive job count")
    # Compile both language scores from exactly the same acoustic search.
    orders = (False, True) if both else (fourgram,)
    root = transfer(base, variant, system, fourgram=orders[0])
    if both and transfer(base, variant, system, fourgram=True) != root:
        raise ValueError("Expected a shared acoustic workspace")
    direct(root, base / "en/data" / split, split, nj)
    for order in orders:
        paired(base, root, f"{system}/{variant}", split, fourgram=order)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("coverage", "graph", "decode", "rescore", "evaluate"))
    parser.add_argument("variant", choices=VARIANTS, nargs="?")
    parser.add_argument("--base", type=Path, default=kaldi_setup.BASE)
    parser.add_argument("--nj", type=int, default=2)
    parser.add_argument("--system", choices=SYSTEMS)
    parser.add_argument("--split", choices=EVALUATION)
    lms = parser.add_mutually_exclusive_group()
    lms.add_argument("--fourgram", action="store_true", help="Use a prepared four-gram LM")
    lms.add_argument("--both", action="store_true", help="Compare both LMs on one acoustic decode")
    args = parser.parse_args()
    base = args.base.resolve()
    if args.action != "evaluate" and (args.split or args.fourgram or args.both):
        parser.error("--split, --fourgram and --both are for evaluate only")
    if args.system and args.action not in ("graph", "evaluate"):
        parser.error("--system is for graph or evaluate only")
    if args.action == "coverage":
        coverage(base)
    elif not args.variant:
        parser.error("Select control, multi or expand")
    elif args.action == "graph":
        if args.system == "wide" or (args.system == "deep" and args.variant != "expand"):
            parser.error("Use graph with scale, or graph expand --system deep")
        graph(base, args.variant, args.system or "scale")
    elif args.action == "rescore":
        rescore(base, args.variant)
    elif args.action == "evaluate":
        if not args.system or not args.split:
            parser.error("Specify --system and --split to evaluate")
        evaluate(
            base,
            args.variant,
            args.system,
            args.split,
            args.nj,
            fourgram=args.fourgram,
            both=args.both,
        )
    else:
        decode(base, args.variant, args.nj)


if __name__ == "__main__":
    main()
