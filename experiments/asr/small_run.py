"""Use the bilingual small model. Graphs are generated scratch space, not shipped files."""

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

LIMIT = 100_000_000
ROOTS = {"en": "variants/en/deep/expand", "zh": "context/zh", "tree": "tree/zh"}
LANGUAGES = {"en": ("en",), "zh": ("zh", "tree")}
LICENSES = {
    "recipes/COPYING",
    "native/licenses/Kaldi.COPYING",
    "native/licenses/OpenFst.COPYING",
    "native/licenses/NOTICES",
}


def is_source(name):
    return name in ("__main__.py", "experiments/__init__.py") or (
        name.startswith("experiments/asr/") and name.count("/") == 2 and name.endswith(".py")
    )


def sizes(app):
    """Count actual bytes, including source, recipes and the ZIP directory."""
    counts = Counter()
    with ZipFile(app) as archive:
        for info in archive.infolist():
            source = is_source(info.filename)
            if info.compress_type and not (
                (source or info.filename in LICENSES) and info.compress_type == ZIP_DEFLATED
            ):
                raise ValueError(
                    "Only Python source and licenses may use outer compression (DEFLATE)"
                )
            group = "python" if source else info.filename.split("/")[0]
            counts[group] += info.compress_size
    size = app.stat().st_size
    if size >= LIMIT:
        raise ValueError(f"Package uses {size} bytes, must be below {LIMIT}")
    counts["container"] = size - counts.total()
    return counts


def _key(app):
    with app.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _graph(name, work, seeds, bin_dir):
    from . import kaldi_setup, small_acoustic, small_adapt, small_en, small_graph, small_lex

    root = work / "kaldi" / ROOTS[name]
    lang = "en" if name == "en" else "zh"
    kaldi_setup.configure(root, lang, work / "recipes", bin_dir, inference=True)
    small_acoustic.unpack((seeds / "acoustic" / f"{name}.sat").read_bytes(), root / "exp/sat")
    graph = seeds / f"{lang}_graph"
    if lang == "zh":
        small_graph.mkgraph(root, root / "data/lang_dense")
    elif (graph / small_lex.NAME).is_file():
        # Both grammars start with the same small vocabulary. Extend in lockstep
        # before composing the decoder, keeping the original n-gram IDs intact.
        folder = small_graph.unpack(graph, root, bin_dir, compile_graph=False)
        small_en.unpack(seeds / "en_lm", root, bin_dir)
        small_lex.unpack(graph, root, bin_dir=bin_dir)
        for asset in (
            "calibrate",
            "syntax.bin",
            "topic.bin",
            "previous.bin",
            "margin.bin",
            "tri.bin",
            "special.bin",
        ):
            if (graph / asset).is_file():
                (root / "data/lang_fourgram" / asset).write_bytes((graph / asset).read_bytes())
        small_graph.mkgraph(root, folder)
    else:
        small_graph.unpack(graph, root, bin_dir)
    basis = seeds / "acoustic" / f"{name}.basis"
    if basis.is_file():
        graph_dir = root / "exp/sat/graph_direct"
        small_adapt.unpack(basis.read_bytes(), graph_dir / "basis.mat")
        if lang == "zh" and (graph / "refine").is_file():
            (graph_dir / "refine").touch()


def _mandarin_inputs(work, seeds, bin_dir, *, secondary):
    """Expand one checked grammar. Both acoustic trees compile their own HCLG."""
    from . import small_graph

    root = work / "kaldi" / ROOTS["zh"]
    folder = small_graph.unpack(seeds / "zh_graph", root, bin_dir, compile_graph=False)
    if secondary:
        other = work / "kaldi" / ROOTS["tree"] / "data/lang_dense"
        shutil.copytree(folder, other, copy_function=os.link)


def prepare(app, work, langs, bin_dir, jobs=1):
    """Expand only requested languages. A failed build cannot serve as a ready cache."""
    from . import small_assets, small_en, small_graph_storage, small_lex, small_storage, small_zh

    names = [name for lang in langs for name in LANGUAGES[lang]]
    work.mkdir(parents=True)
    with TemporaryDirectory(dir=work) as tmp:
        seeds = Path(tmp)
        # A build can atomically replace the path while the decoder compiles
        # HCLG. Hash the exact file descriptor that supplied the seeds.
        with app.open("rb") as stream, ZipFile(stream) as archive:
            stream.seek(0)
            key = hashlib.file_digest(stream, "sha256").hexdigest()
            members = archive.namelist()
            embedded = any(name.startswith("native/") for name in members)
            if embedded:
                from . import small_native

                if bin_dir is not None:
                    raise ValueError("The bundled speech tools cannot be overridden by --bin")
                bin_dir = small_native.unpack(archive, work / "native")
            bin_dir = (bin_dir or Path(".cache/kaldi/env/bin")).resolve()
            single = "zh" in langs and "zh_graph/single" in members
            if single:
                if any(name.startswith("acoustic/tree.") for name in members):
                    raise ValueError("Conflicting Mandarin model selection")
                names.remove("tree")
            models = {f"acoustic/{name}.{kind}" for name in names for kind in ("sat", "basis")}
            if "recipes/wsj.xz" in members:
                from . import small_recipes

                if set(members).intersection(small_recipes.SCRIPTS):
                    raise ValueError("Duplicate WSJ scripts")
                small_recipes.restore(archive.read(small_recipes.BLOCK), work)
                members.remove(small_recipes.BLOCK)
            for item in members:
                if item.startswith("recipes/"):
                    path = Path(archive.extract(item, work))
                    if "/wsj/s5/" in item:
                        path.chmod(0o755)
                elif item in models or item.startswith(tuple(f"{lang}_" for lang in langs)):
                    path = Path(archive.extract(item, seeds))
                    if item.endswith((".sat", ".kn", ".basis")):
                        data = path.read_bytes()
                        restored = small_storage.restore(item, data)
                        if restored is not data:
                            path.write_bytes(restored)
        small_graph_storage.restore_graphs(seeds)
        if "zh" in names:
            _mandarin_inputs(work, seeds, bin_dir, secondary="tree" in names)
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            tasks = [pool.submit(_graph, n, work, seeds, bin_dir) for n in names]
            for task in tasks:
                task.result()
        for lang in langs:
            if lang == "en" and (seeds / "en_graph" / small_lex.NAME).is_file():
                continue
            codec = small_en if lang == "en" else small_zh
            codec.unpack(seeds / f"{lang}_lm", work / "kaldi" / ROOTS[lang], bin_dir)
    flags = ["single-zh"] if single else []
    if embedded:
        flags.append("native")
    metadata = [key, *langs, *flags]
    fingerprint, _ = small_assets.inspect(work, metadata)
    (work / ".ready").write_text(" ".join([*metadata, fingerprint]) + "\n")


def listen(app, work, lang, wavs, *, same_speaker=False, history=()):
    from . import kaldi_listen

    key, *langs = (work / ".ready").read_text().split()
    if lang not in langs or key != _key(app):
        raise ValueError("Wrong package or language in this workspace")
    if "native" in langs:
        from . import small_native

        small_native.check_commands(work.resolve() / "native")
    lm, system = ("compact", "deep") if lang == "en" else ("blend", "context")
    if history:
        if same_speaker or len(wavs) != 1:
            raise ValueError("History requires exactly one current WAV")
        same_speaker = True
        wavs = [*history, *wavs]
    if lang == "zh" and ("single-zh" in langs or (same_speaker and len(wavs) > 1)):
        lm = "charlm"
    if same_speaker:
        with kaldi_listen.diagnostics():
            texts = kaldi_listen.transcribe_batch(
                lang, wavs, base=work / "kaldi", system=system, lm=lm
            )
        print(*texts[len(history) :], sep="\n", flush=True)
        return
    for wav in wavs:
        with kaldi_listen.diagnostics():
            text = kaldi_listen.transcribe(lang, wav, base=work / "kaldi", system=system, lm=lm)
        print(text, flush=True)


def main():
    app = Path(sys.argv[0]).resolve()
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    commands.add_parser("info", help="Show the complete byte budget")
    verify = commands.add_parser("verify", help="Check the expanded decoder and report cache bytes")
    verify.add_argument("work", type=Path, help="Prepared directory")
    setup = commands.add_parser("prepare", help="Keep expanded graphs for repeated use")
    setup.add_argument("work", type=Path, help="New directory")
    setup.add_argument("--lang", choices=LANGUAGES, help="Default: both")
    decode = commands.add_parser("listen", help="Transcribe mono 16 kHz PCM16 WAVs")
    decode.add_argument("lang", choices=LANGUAGES)
    decode.add_argument("wav", type=Path, nargs="+")
    decode.add_argument("--work", type=Path, help="Reuse a prepared workspace")
    speaker = decode.add_mutually_exclusive_group()
    speaker.add_argument(
        "--same-speaker",
        action="store_true",
        help="Adapt jointly across one speaker's full batch. Default: independent WAVs.",
    )
    speaker.add_argument(
        "--history",
        type=Path,
        nargs="+",
        default=(),
        metavar="PAST_WAV",
        help="Replay earlier WAVs from this speaker and output only the current WAV.",
    )
    for cmd in (setup, decode):
        cmd.add_argument("--bin", type=Path, help="External Kaldi tools for a package without them")
        cmd.add_argument("--jobs", type=int, choices=(1, 2, 3), default=1, help="Graph builds")
    args = p.parse_args()
    counts = sizes(app)
    if args.command == "info":
        for name, size in counts.items():
            print(name, size)
        print("total", counts.total())
        return
    try:
        _dispatch(app, args)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        p.error(str(exc))


def _dispatch(app, args):
    if args.command == "verify":
        from . import small_assets

        key = _key(app)
        digest, sizes = small_assets.verify(args.work, key)
        print("package_sha256", key)
        print("cache_sha256", digest)
        for group, count in sorted(sizes.items()):
            print(group, count)
        print("cache_bytes", sizes.total())
        return

    from .kaldi_listen import _validate, diagnostics

    def expand(work, langs):
        print("Building local search graphs. This can take several minutes.", file=sys.stderr)
        with diagnostics():
            prepare(app, work, langs, args.bin, args.jobs)

    if args.command == "prepare":
        langs = [args.lang] if args.lang else list(LANGUAGES)
        expand(args.work.absolute(), langs)
        return
    if args.history and len(args.wav) != 1:
        raise ValueError("History requires exactly one current WAV")

    def decode(work):
        listen(app, work, args.lang, args.wav, same_speaker=args.same_speaker, history=args.history)

    if args.work:
        decode(args.work.absolute())
    else:
        for wav in (*args.history, *args.wav):
            _validate(wav)
        with TemporaryDirectory() as tmp:
            work = Path(tmp) / "runtime"
            expand(work, [args.lang])
            decode(work)
