"""Build a bilingual CPU recognizer from prepared training assets. No test inputs."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo

from . import kaldi_pack, small_acoustic, small_recipes, small_run
from .kaldi_setup import BASE

MODULES = (
    *kaldi_pack.MODULES,
    "kaldi_calibration",
    "kaldi_lm",
    "kaldi_margin",
    "kaldi_syntax",
    "kaldi_tiny",
    "small_acoustic",
    "small_adapt",
    "small_assets",
    "small_centroids",
    "small_compact_context",
    "small_context",
    "small_en",
    "small_en_entropy",
    "small_extended",
    "small_fidelity",
    "small_graph",
    "small_graph_compact",
    "small_graph_en",
    "small_graph_mix",
    "small_graph_predict",
    "small_graph_storage",
    "small_graph_zh",
    "small_lattice",
    "small_lex",
    "small_lex_joint",
    "small_lex_storage",
    "small_recipes",
    "small_run",
    "small_sat_storage",
    "small_storage",
    "small_symbol",
    "small_zh",
    "small_zh_full",
    "small_zh_joint",
    "small_zh_prior",
)


def _runtime_modules(assets, *, joint=False, encoded=None):
    """Drop only lazy imports that cannot be reached from these deployment seeds."""
    from . import small_lex, small_zh

    def prefix(path, size=4):
        if path.is_symlink() or not path.is_file():
            return b""
        with path.open("rb") as f:
            return f.read(size)

    # The zipapp has no causal command. Keep the registration order deterministic.
    omit = {"kaldi_causal"}
    graph = assets / "en_graph"
    if prefix(graph / "guide") != b"mix1":
        omit.add("small_graph_mix")
    for name, tag, module in (
        (small_lex.NAME, b"LSX2", "small_lex_joint"),
        ("tri.bin", b"TCS1", "small_symbol"),
    ):
        data = (encoded or {}).get(f"en_graph/{name}")
        if (prefix(graph / name) if data is None else data[:4]) != tag:
            omit.add(module)
    if prefix(assets / "en_lm/english.lm") != b"EN4D":
        omit.add("small_graph_predict")
    if not (graph / "calibrate").is_file():
        omit.add("kaldi_calibration")
    if not (graph / "margin.bin").is_file():
        omit.add("kaldi_margin")
    if not any((graph / name).is_file() for name in ("tri.bin", "special.bin")):
        omit.add("kaldi_tiny")
        # The tiny topic reranker shares Syntax's posterior reader.
        if not (graph / "syntax.bin").is_file():
            omit.add("kaldi_syntax")
    if not (assets / "zh_lm" / small_zh.PRIOR).is_file():
        omit.add("small_zh_prior")
    if not joint or "small_zh_prior" not in omit:
        omit.add("small_zh_full")
    if not joint:
        omit.add("small_zh_joint")
        if prefix(assets / "en_lm/english.lm") in (b"EN4A", b"EN4B"):
            omit.add("small_en_entropy")

    # The context stream is bound to a vocabulary and LM by a 36-byte header.
    pairs = graph / small_lex.PAIRS
    if not pairs.is_file():
        omit.update(("small_context", "small_extended", "small_compact_context"))
    else:
        head = prefix(pairs, 42)
        if head[:4] in (b"CTX1", b"CTX2"):
            if head[36:40] == b"CTX4":
                omit.add("small_compact_context")
            elif head[36:] == b"\xfd7zXZ\0":
                omit.update(("small_extended", "small_compact_context"))

    # Both lattice codecs use GMC3 helpers. Both languages and the second Mandarin model
    # can choose different codecs. For unrecognized seeds, keep every decoder.
    models = {prefix(path) for path in (assets / "acoustic").glob("*.sat")}
    if models and all(
        tag.startswith((b"x", b"BZh"))
        or tag in (b"GMC3", b"GMC4", b"GMC5", b"GMC6", b"GMC7", b"PRD1", b"PRD2", b"PRD3", b"HLR1")
        for tag in models
    ):
        if not models.intersection((b"GMC4", b"GMC5", b"GMC6", b"GMC7")):
            omit.add("small_lattice")
        if not models.intersection((b"GMC3", b"GMC4", b"GMC5", b"GMC6", b"GMC7")):
            omit.add("small_centroids")
        if not models.intersection((b"PRD1", b"PRD2", b"PRD3")):
            omit.add("small_fidelity")
    return tuple(name for name in MODULES if name not in omit)


def _write(app, assets, *, max_bytes=None):
    """Store the sources verbatim and reject a package even one byte over budget."""
    from . import (
        small_en_entropy,
        small_graph_storage,
        small_lex_joint,
        small_storage,
        small_symbol,
        small_zh_full,
        small_zh_joint,
    )

    joint = small_zh_joint.store(assets) or small_zh_full.store(assets)
    combined = joint | small_lex_joint.store(assets) | small_symbol.store(assets)
    scripts = small_recipes.collect(assets)
    with ZipFile(app, "w") as z:
        z.writestr(ZipInfo("__main__.py"), b"from experiments.asr.small_run import main\nmain()\n")
        for pkg in ("experiments", "experiments/asr"):
            z.writestr(ZipInfo(f"{pkg}/__init__.py"), b"")
        for name in _runtime_modules(assets, joint=bool(joint), encoded=combined):
            if name == "small_recipes" and scripts is None:
                continue
            src = kaldi_pack.SOURCE / f"{name}.py"
            z.writestr(ZipInfo(f"experiments/asr/{src.name}"), src.read_bytes())
        if scripts is not None:
            z.writestr(ZipInfo(small_recipes.BLOCK), scripts)
        for f in sorted(assets.rglob("*")):
            if f.is_symlink():
                raise ValueError("Deployment assets must not contain symlinks")
            if f.is_file():
                name = f.relative_to(assets).as_posix()
                if scripts is not None and name in small_recipes.SCRIPTS:
                    continue
                if name in combined:
                    z.writestr(ZipInfo(name), combined[name])
                    continue
                content = small_graph_storage.store(name, f.read_bytes(), assets)
                if name == "en_lm/english.lm":
                    content = small_en_entropy.repack(content)
                z.writestr(ZipInfo(name), small_storage.store(name, content))
    counts = small_run.sizes(app)
    if max_bytes is not None and counts.total() >= max_bytes:
        raise ValueError(f"Package uses {counts.total()} bytes, must be below {max_bytes}")
    return counts


def _sat_paths(name, clean460):
    """Keep the transform source paired with the selected pre-MMI model."""
    # The expanded English graph copies the model but not the training archives.
    if name == "en" and clean460:
        from . import kaldi_clean_fit, kaldi_variants

        sat = kaldi_clean_fit.completed_sat(BASE)
        lang = BASE / kaldi_clean_fit.WORK / "data/lang"
        if (sat / "phones.txt").read_bytes() != (lang / "phones.txt").read_bytes():
            raise ValueError("Training phone IDs changed after the clean-460 fit")
        # The deployment lexicon can change independently of the training snapshot.
        kaldi_variants.check_phones(lang, BASE / small_run.ROOTS["en"] / "data/lang_books")
        return sat, sat
    model = BASE / small_run.ROOTS[name] / "exp/sat"
    source = BASE / "deep/en/exp/sat" if name == "en" else model
    return model, source


def _pack_speaker(assets, name, *, clean460=False, english_curvature=False):
    from . import small_adapt

    model, source = _sat_paths(name, clean460)
    if (source / ".complete").read_bytes() != (model / ".complete").read_bytes():
        raise ValueError("Training transforms do not match this acoustic model")
    if name == "en" and english_curvature:
        from . import kaldi_basis_fit

        payload = kaldi_basis_fit.pack(source)
    else:
        payload = small_adapt.pack(source)
    (assets / "acoustic" / f"{name}.basis").write_bytes(payload)


def _pack_syntax(
    graph,
    labels,
    *,
    clean460=False,
    topic=None,
    previous=False,
    class_lm=None,
    common=False,
    tuned=False,
    class_topic=False,
):
    """Use exactly the vocabulary that small_lex restores on a fresh host."""
    from . import english_text, kaldi_full, kaldi_syntax_fit, small_lex

    words, *_ = small_lex._extension(graph, labels)
    if clean460:
        from . import kaldi_clean_fit

        texts = kaldi_clean_fit.transcripts(BASE / kaldi_clean_fit.WORK)
    else:
        texts = english_text.sentences()
    with TemporaryDirectory(dir=graph.parent) as tmp:
        wordfile = Path(tmp) / "words.txt"
        wordfile.write_text("".join(f"{w} {i}\n" for w, i in words.items()))
        table = kaldi_syntax_fit.build(kaldi_full.FOURGRAM, wordfile, texts, temp_dir=tmp)
        if class_lm is not None:
            from . import kaldi_tiny_fit

            tables = kaldi_tiny_fit.build(
                class_lm,
                wordfile,
                table,
                temp_dir=tmp,
                common=common,
                topic=class_topic,
                tuned=tuned,
            )
            names = ["tri.bin", "special.bin"]
            if class_topic:
                names.append("topic.bin")
            for name, data in zip(names, tables, strict=True):
                (graph / name).write_bytes(data)
            return
        if topic is not None:
            from . import kaldi_topic_fit

            profiles, order = kaldi_topic_fit.tables(
                topic, wordfile, temp_dir=tmp, syntax=table if previous else None
            )
            (graph / "topic.bin").write_bytes(profiles)
            if order is not None:
                (graph / "previous.bin").write_bytes(order)
    (graph / "syntax.bin").write_bytes(table)


_LATTICE = ("lattice", "wiener", "paired")
_CODECS = ("relative", "centroid", *_LATTICE, "predictive", "e8")


def _precision(language, step, si_step, bits, codec):
    """Validate all quantizers before opening training assets."""
    if codec not in _CODECS:
        raise ValueError(f"Unknown {language} acoustic codec")
    if codec in ("centroid", *_LATTICE):
        if bits is not None:
            raise ValueError(f"{codec.title()} coding uses its own log weight grid")
        if any(type(v) is not int or not 10 <= v <= 2000 for v in (step, si_step)):
            raise ValueError(
                f"{codec.title()} coding requires --{language}-step and --{language}-si-step in [10, 2000]"
            )
        return codec, step, si_step, None
    if step is None:
        if codec != "relative":
            raise ValueError(f"{codec} requires --{language}-step")
        if si_step is not None or bits is not None:
            raise ValueError(f"SI and mixture weight options require --{language}-step")
        return None
    if type(step) is not int or not 1 <= step <= 250:
        raise ValueError(f"Expected an integer {language} quantization step in [1, 250]")
    if si_step is not None and (type(si_step) is not int or not 1 <= si_step <= 500):
        raise ValueError("Expected an integer SI step in [1, 500]")
    if bits is not None and (type(bits) is not int or bits not in (15, 16)):
        raise ValueError("Expected a 15- or 16-bit probability grid")
    if codec != "relative" and bits == 16:
        raise ValueError("Predictive and E8 coding use a 15-bit probability grid")
    if codec == "e8" and (step % 2 or (si_step or 0) % 2):
        raise ValueError("E8 coding requires even steps")
    return codec, step, si_step or 2 * step, bits


def _pair_options(name, model, training):
    from . import small_mmi, small_pair

    # Only the original training tree has alignment archives. In particular,
    # never infer the PDF numbers from a separately fitted recognizer.
    if model != training:
        small_mmi._check_origin(model, training)
        for file in ("final.mdl", "final.alimdl"):
            if (model / file).read_bytes() != (training / file).read_bytes():
                raise ValueError("Paired coding requires matching training GMMs")
    frames, edges = small_pair.training_counts(
        training, BASE / "env/bin", missing=small_mmi.ZH_MISSING if name == "zh" else None
    )
    return {"share": 0.14, "occupancy": frames, "boundaries": edges}


def _acoustic(name, sat, fit, precision, *, gaussians=None, training=None):
    original = sat
    if fit is not None:
        from . import small_mmi

        if precision is None:
            return small_mmi.packed(fit, sat, lang=name)
        # Verify the unmodified export, then quantize its original floats once.
        small_mmi.packed(fit, sat, lang=name, raw_base=BASE)
        sat = fit / "export/exp/sat"
    if precision is None:
        return small_acoustic.pack(sat)
    codec, step, si_step, bits = precision
    if codec in _LATTICE:
        from . import small_lattice

        options = _pair_options(name, original, training or original) if codec == "paired" else {}
        return small_lattice.pack(
            sat, step, si_step, full_shrink=codec == "wiener", gaussians=gaussians, **options
        )
    if codec == "centroid":
        from . import small_centroids

        return small_centroids.pack(sat, step, si_step)
    if codec in ("predictive", "e8"):
        from . import small_fidelity

        return small_fidelity.pack(sat, step, si_step, lattice=codec == "e8")
    return small_acoustic.pack_relative(sat, step, si_step, weight_bits=bits)


def build(
    output,
    english_bytes,
    *,
    adapted=True,
    lexicon=None,
    mmi=None,
    mmi_zh=None,
    refine_zh=False,
    word_pairs=False,
    extended_pairs=False,
    context_bytes=None,
    english_entropy=False,
    english_grammar=None,
    english_guide=False,
    english_interpolate=False,
    english_predictive=False,
    english_half_nat=False,
    english_implicit=False,
    english_cascade=False,
    english_step=None,
    english_codec="relative",
    english_gaussians=None,
    english_si_step=None,
    english_weight_bits=None,
    mandarin_step=None,
    mandarin_codec="relative",
    mandarin_gaussians=None,
    mandarin_si_step=None,
    mandarin_weight_bits=None,
    english_curvature=False,
    calibration=None,
    english_syntax=False,
    english_class_lm=None,
    english_common=False,
    english_arc_fit=False,
    english_class_topic=False,
    clean460=False,
    english_topic=None,
    english_previous=False,
    english_margin=None,
    syntax_hours=None,
    max_bytes=None,
    single_zh=False,
    news_stride=1,
    sparse_zh=False,
):
    from . import small_en, small_graph, small_lex, small_zh

    if max_bytes is not None and (
        type(max_bytes) is not int or not 1 <= max_bytes <= small_run.LIMIT
    ):
        raise ValueError(f"--max-bytes must be an integer in [1, {small_run.LIMIT}]")
    if refine_zh and not adapted:
        raise ValueError("--refine-zh requires speaker bases")
    if type(news_stride) is not int or news_stride < 0:
        raise ValueError("--news-stride requires a nonnegative integer")
    if sparse_zh and news_stride != 1:
        raise ValueError("--sparse-zh uses full training text, omit --news-stride")
    if english_curvature and not adapted:
        raise ValueError("--english-curvature requires speaker bases")
    if english_guide and english_interpolate:
        raise ValueError("Use only one English first-pass guide")
    if (english_guide or english_interpolate) and (
        english_grammar != "shared" or english_class_lm is None
    ):
        option = "--english-interpolate" if english_interpolate else "--english-guide"
        raise ValueError(f"{option} requires --english-grammar shared and --english-class-lm")
    if english_grammar == "shared":
        if lexicon is None:
            raise ValueError("Shared grammar requires --lexicon")
    elif english_grammar is not None and (
        type(english_grammar) is not int or not 1 <= english_grammar <= 15
    ):
        raise ValueError("--english-grammar requires an integer in [1, 15] or shared")
    if context_bytes is not None and (type(context_bytes) is not int or context_bytes < 1):
        raise ValueError("--context-bytes requires a positive integer")
    if extended_pairs or context_bytes is not None:
        word_pairs = True
    if word_pairs and lexicon is None:
        raise ValueError("--word-pairs requires --lexicon")
    if english_topic is not None and not english_syntax:
        raise ValueError("--english-topic requires --english-syntax")
    if english_previous and english_topic is None:
        raise ValueError("--english-previous requires --english-topic")
    if english_margin is not None:
        if not english_syntax:
            raise ValueError("--english-margin requires --english-syntax")
        from . import kaldi_margin

        margin = english_margin.read_bytes()
        kaldi_margin.decode(margin)
    if english_class_lm is not None and (english_syntax or calibration is None):
        raise ValueError("--english-class-lm requires --calibrate-en without --english-syntax")
    if english_common and english_class_lm is None:
        raise ValueError("--english-common requires --english-class-lm")
    if english_arc_fit and not english_common:
        raise ValueError("--english-arc-fit requires --english-common")
    if english_class_topic and english_class_lm is None:
        raise ValueError("--english-class-topic requires --english-class-lm")
    syntax = english_syntax or english_class_lm is not None
    if syntax_hours is not None and (not syntax or syntax_hours not in (100, 460)):
        raise ValueError(
            "--syntax-hours requires --english-syntax or --english-class-lm and 100 or 460"
        )
    if english_syntax and calibration is None:
        raise ValueError("--english-syntax requires --calibrate-en")
    if calibration is not None and (
        calibration not in ("single", "fast") or lexicon is None or not adapted
    ):
        raise ValueError("English calibration requires an expanded lexicon and speaker bases")
    for lang, count, codec in (
        ("english", english_gaussians, english_codec),
        ("mandarin", mandarin_gaussians, mandarin_codec),
    ):
        if count is not None and (type(count) is not int or count < 1 or codec not in _LATTICE):
            raise ValueError(
                f"--{lang}-gaussians requires a positive count and a lattice, wiener or paired codec"
            )
    settings = {
        "en": _precision(
            "english", english_step, english_si_step, english_weight_bits, english_codec
        ),
        "zh": _precision(
            "mandarin", mandarin_step, mandarin_si_step, mandarin_weight_bits, mandarin_codec
        ),
    }
    if output.suffix != ".pyz" or output.is_symlink():
        raise ValueError("Choose a regular .pyz output")
    if word_pairs or syntax:
        from . import kaldi_full

        kaldi_full.verify_archive(kaldi_full.FOURGRAM)
    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        assets = Path(tmp) / "assets"
        small_recipes.pack(BASE / "source", assets / "recipes")
        (assets / "acoustic").mkdir()
        fits = {"en": mmi, "zh": mmi_zh}
        # The secondary Mandarin tree has a different state inventory.
        budgets = {"en": english_gaussians, "zh": mandarin_gaussians}
        for name in small_run.ROOTS:
            if name == "tree" and single_zh:
                continue
            sat, training = _sat_paths(name, clean460)
            precision = settings["en" if name == "en" else "zh"]
            data = _acoustic(
                name,
                sat,
                fits.get(name),
                precision,
                gaussians=budgets.get(name),
                training=training,
            )
            (assets / "acoustic" / f"{name}.sat").write_bytes(data)
            if adapted:
                _pack_speaker(assets, name, clean460=clean460, english_curvature=english_curvature)
        for lang, codec in (("zh", small_zh), ("en", small_en)):
            root = BASE / small_run.ROOTS[lang]
            options = (
                {"english_grammar": english_grammar} if lang == "en" and english_grammar else {}
            )
            small_graph.pack(root, assets / f"{lang}_graph", **options)
            if lang == "en" and (english_guide or english_interpolate):
                (assets / "en_graph/guide").write_bytes(b"mix1" if english_interpolate else b"")
            if lang == "zh" and single_zh:
                (assets / "zh_graph/single").touch()
            if lang == "zh" and refine_zh:
                (assets / "zh_graph/refine").touch()
            if lang == "en":
                codec.pack(
                    root,
                    assets / "en_lm",
                    budget=english_bytes,
                    coverage=True,
                    entropy=english_entropy,
                    predictive=english_predictive,
                    half_nat=english_half_nat,
                    implicit=english_implicit,
                    cascade=english_cascade,
                )
                if lexicon is not None:
                    small_lex.pack(
                        root / "data/lang_books",
                        BASE / "variants/en/expand/data/local/dict",
                        lexicon,
                        assets / "en_graph",
                    )
                    if calibration:
                        (assets / "en_graph/calibrate").write_text(calibration + "\n")
                    if syntax:
                        _pack_syntax(
                            assets / "en_graph",
                            root / "data/lang_books/words.txt",
                            clean460=clean460 if syntax_hours is None else syntax_hours == 460,
                            topic=english_topic,
                            previous=english_previous,
                            class_lm=english_class_lm,
                            common=english_common,
                            tuned=english_arc_fit,
                            class_topic=english_class_topic,
                        )
                    if english_margin is not None:
                        (assets / "en_graph/margin.bin").write_bytes(margin)
                    if word_pairs:
                        small_lex.pack_pairs(
                            kaldi_full.FOURGRAM,
                            assets / "en_graph",
                            assets / "en_lm",
                            root / "data/lang_books/words.txt",
                            extended=extended_pairs,
                            budget=context_bytes,
                            lexicon=lexicon,
                        )
            elif sparse_zh:
                from . import small_zh_prior_fit

                small_zh_prior_fit.pack(root, assets / "zh_lm")
            else:
                codec.pack(root, assets / "zh_lm", budget=15_000_000, news_stride=news_stride)
        app = Path(tmp) / "model.pyz"
        counts = _write(app, assets, max_bytes=max_bytes)
        app.replace(output)
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--max-bytes", type=int, help="Exclusive byte limit on the entire bilingual file"
    )
    parser.add_argument(
        "--clean460", action="store_true", help="Use clean-460 English SAT and its speaker basis"
    )
    parser.add_argument("--english-bytes", type=int, default=46_600_000)
    parser.add_argument(
        "--english-curvature",
        action="store_true",
        help="Choose English adaptation directions using the original SAT likelihood curvature",
    )
    parser.add_argument(
        "--syntax-hours",
        type=int,
        choices=(100, 460),
        help="Override the English transcript partition for class counts only",
    )
    parser.add_argument(
        "--english-topic",
        type=Path,
        help="Use same-sentence associations from librispeech-lm-norm.txt.gz",
    )
    parser.add_argument(
        "--english-previous",
        action="store_true",
        help="Use frequent words to check the class of the preceding word",
    )
    parser.add_argument(
        "--english-margin",
        type=Path,
        help="Use word and gap log odds from kaldi_margin_fit",
    )
    parser.add_argument(
        "--calibrate-en", choices=("single", "fast"), help="Reweight complete English word lattices"
    )
    parser.add_argument(
        "--english-syntax",
        action="store_true",
        help="Use class trigrams from the chosen English training split",
    )
    parser.add_argument(
        "--english-common",
        action="store_true",
        help="Keep more backoff cost when two common words have no stored transition",
    )
    parser.add_argument(
        "--english-arc-fit",
        action="store_true",
        help="Use speaker-held-out SAT calibration of the tiny English class scores",
    )
    parser.add_argument(
        "--english-class-topic",
        action="store_true",
        help="Break close posterior ties with distant words from the class training corpus",
    )
    parser.add_argument(
        "--english-class-lm",
        type=Path,
        metavar="LIBRISPEECH_LM",
        help="Use a class fallback during calibration, built from librispeech-lm-norm.txt.gz",
    )
    for language in ("english", "mandarin"):
        parser.add_argument(
            f"--{language}-codec",
            choices=_CODECS,
            default="relative",
            help=(
                "Centroid, lattice, wiener and paired require both steps. "
                "Paired uses the original training alignments. Wiener applies full shrinkage "
                "to the lattice coefficients. Predictive and E8 use 15-bit weights. "
                "E8 requires even steps."
            ),
        )
        parser.add_argument(
            f"--{language}-step",
            type=int,
            help="GMM precision in thousandths of a standard deviation, for all fits of this language",
        )
        parser.add_argument(
            f"--{language}-si-step", type=int, help="Override the alignment model's doubled step"
        )
        parser.add_argument(
            f"--{language}-weight-bits",
            type=int,
            choices=(15, 16),
            help="Round common mixture weights",
        )
        parser.add_argument(
            f"--{language}-gaussians",
            type=int,
            help="Merge components in the primary SAT and alignment models before lattice coding",
        )
    guide = parser.add_mutually_exclusive_group()
    guide.add_argument(
        "--english-guide",
        action="store_true",
        help="Reuse word classes during first-pass English search",
    )
    guide.add_argument(
        "--english-interpolate",
        action="store_true",
        help="Mix explicit English trigrams with shorter histories and existing word classes",
    )
    parser.add_argument(
        "--english-grammar",
        type=lambda s: s if s == "shared" else int(s),
        choices=[*range(1, 16), "shared"],
        help="First-pass cost units per nat, or derive the trigram from the compact English LM",
    )
    parser.add_argument(
        "--english-entropy", action="store_true", help="Encode conditional word ranks and costs"
    )
    parser.add_argument(
        "--english-cascade",
        action="store_true",
        help="Prune in two passes to re-estimate missing phrase costs (implies implicit)",
    )
    parser.add_argument(
        "--english-implicit",
        action="store_true",
        help="Derive word order from unigram scores instead of shipping a rank table",
    )
    parser.add_argument(
        "--english-half-nat",
        action="store_true",
        help="Use half-nat conditional costs to retain more English phrases (implies predictive)",
    )
    parser.add_argument(
        "--english-predictive",
        action="store_true",
        help="Reserve useful word histories and predict with quantized suffixes (implies entropy)",
    )
    parser.add_argument("--no-basis", action="store_true", help="Omit short-clip speaker bases")
    parser.add_argument(
        "--lexicon", type=Path, help="Extend English with OpenSLR 11 pronunciations"
    )
    parser.add_argument("--mmi", type=Path, help="Use a verified small_mmi English export")
    parser.add_argument("--mmi-zh", type=Path, help="Use a verified small_mmi Mandarin export")
    parser.add_argument(
        "--refine-zh", action="store_true", help="Re-estimate both Mandarin short-clip transforms"
    )
    parser.add_argument(
        "--word-pairs", action="store_true", help="Score common contexts of new English words"
    )
    parser.add_argument(
        "--context-bytes",
        type=int,
        help="Budget for selected rare-word pairs, triples, pronunciations and compounds",
    )
    parser.add_argument(
        "--extended-pairs",
        action="store_true",
        help="Use more rare-word pairs, trigrams and alternate pronunciations (implies --word-pairs)",
    )
    parser.add_argument(
        "--single-zh", action="store_true", help="Decode Mandarin using only the primary model"
    )
    parser.add_argument(
        "--sparse-zh", action="store_true", help="Use compact information-weighted transitions"
    )
    parser.add_argument(
        "--news-stride",
        type=int,
        default=1,
        help="Use every Nth news fragment and all AISHELL training sentences. Zero omits news.",
    )
    args = parser.parse_args()
    sizes = build(
        args.output,
        args.english_bytes,
        max_bytes=args.max_bytes,
        single_zh=args.single_zh,
        news_stride=args.news_stride,
        sparse_zh=args.sparse_zh,
        adapted=not args.no_basis,
        lexicon=args.lexicon,
        mmi=args.mmi,
        mmi_zh=args.mmi_zh,
        refine_zh=args.refine_zh,
        word_pairs=args.word_pairs,
        extended_pairs=args.extended_pairs,
        context_bytes=args.context_bytes,
        english_entropy=args.english_entropy,
        english_grammar=args.english_grammar,
        english_guide=args.english_guide,
        english_interpolate=args.english_interpolate,
        english_predictive=args.english_predictive,
        english_half_nat=args.english_half_nat,
        english_implicit=args.english_implicit,
        english_cascade=args.english_cascade,
        english_step=args.english_step,
        english_codec=args.english_codec,
        english_gaussians=args.english_gaussians,
        english_si_step=args.english_si_step,
        english_weight_bits=args.english_weight_bits,
        mandarin_step=args.mandarin_step,
        mandarin_codec=args.mandarin_codec,
        mandarin_gaussians=args.mandarin_gaussians,
        mandarin_si_step=args.mandarin_si_step,
        mandarin_weight_bits=args.mandarin_weight_bits,
        english_curvature=args.english_curvature,
        calibration=args.calibrate_en,
        english_syntax=args.english_syntax,
        english_class_lm=args.english_class_lm,
        english_common=args.english_common,
        english_arc_fit=args.english_arc_fit,
        english_class_topic=args.english_class_topic,
        english_topic=args.english_topic,
        english_previous=args.english_previous,
        english_margin=args.english_margin,
        syntax_hours=args.syntax_hours,
        clean460=args.clean460,
    )
    print(dict(sizes), sizes.total(), "bytes")
