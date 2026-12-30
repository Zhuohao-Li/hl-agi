"""Compare English SAT decoding with more readings or more words, one change at a time.

Run coverage for the OOV counts. For each variant run graph once, then decode
and rescore. The latter compares the OpenSLR 11 1e-7 trigram alone and with
the two unchanged VoxForge passes at the existing kaldi_scaled settings.
Control copies the scale SAT graph. Multi keeps its word list, and expand
keeps a single reading per word while adding 10,000 OpenSLR 11 unigrams.
"""

import argparse
import gzip
import re
import shutil
from collections import defaultdict
from pathlib import Path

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
    pronounce,
)

SPLITS = ("dev", "validation")
VARIANTS = ("control", "multi", "expand")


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


def graph(base, variant):
    root = workspace(base, variant)
    trained = base / "scale/en"
    sat = trained / "exp/sat"
    stamp = (trained / "train.sha256").read_text()
    if not stamp.strip() or (sat / ".complete").read_text() != stamp:
        raise ValueError("Mismatched SAT training manifest")
    root.mkdir(parents=True)
    kaldi_setup.configure(root, "en", base / "source", base / "env/bin")
    model = root / "exp/sat"
    model.mkdir(parents=True)
    for name in (
        "tree",
        "final.mat",
        "final.mdl",
        "final.alimdl",
        "splice_opts",
        "cmvn_opts",
        "phones.txt",
    ):
        shutil.copyfile(sat / name, model / name)
    (model / ".complete").write_text(stamp)
    if variant == "control":
        shutil.copytree(sat / "graph_direct", model / "graph_direct")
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


def decode(base, variant, nj):
    root = workspace(base, variant)
    if nj < 1 or not (root / "exp/sat/graph_direct/HCLG.fst").is_file():
        raise ValueError("Expected a built graph and positive job count")
    for split in SPLITS:
        data = base / "en/data" / split
        kaldi_scale_decode.inputs(data, root / "data" / split)
        jobs = min(nj, len(kaldi_scale_decode.keys(data / "spk2utt")))
        hyp = kaldi_decode.decode(root, "sat", "direct", split, sat=True, nj=jobs)
        report(variant, split, kaldi_score.read(data, root / "exp/sat/graph_direct/words.txt", hyp))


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
        kaldi_full.rescore(root, split)
        for name in ("vox", "adapt"):
            for item in (f"graph_{name}", f"decode_{name}_{split}"):
                kaldi_refresh.link(base / "en/exp/vox" / item, root / "exp/vox" / item)
        with kaldi_fusion.session(root, split) as engine:
            single = engine.blend({kaldi_fusion.Source(root, "full", 18): 1})
        fused = kaldi_scaled.predict(root, split, "en")
        data = base / "en/data" / split
        report(f"{variant} full18", split, kaldi_score.compare(data, single))
        report(f"{variant} scaled", split, kaldi_score.compare(data, fused))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("coverage", "graph", "decode", "rescore"))
    parser.add_argument("variant", choices=VARIANTS, nargs="?")
    parser.add_argument("--base", type=Path, default=kaldi_setup.BASE)
    parser.add_argument("--nj", type=int, default=2)
    args = parser.parse_args()
    base = args.base.resolve()
    if args.action == "coverage":
        coverage(base)
    elif not args.variant:
        parser.error("Select control, multi or expand")
    elif args.action == "graph":
        graph(base, args.variant)
    elif args.action == "rescore":
        rescore(base, args.variant)
    else:
        decode(base, args.variant, args.nj)


if __name__ == "__main__":
    main()
