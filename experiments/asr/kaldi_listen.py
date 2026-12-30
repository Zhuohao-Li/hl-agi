"""Transcribe 16 kHz mono PCM16 WAVs with a local Kaldi SAT model."""

import argparse
import math
import os
import subprocess
import sys
import wave
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile

from . import (
    kaldi_charlm,
    kaldi_compare,
    kaldi_context,
    kaldi_decode,
    kaldi_full,
    kaldi_fusion,
    kaldi_gate,
    kaldi_large,
    kaldi_mandarin,
    kaldi_mbr,
    kaldi_news,
    kaldi_recipe,
    kaldi_rescore,
    kaldi_scaled,
    kaldi_score,
    kaldi_vox,
    kaldi_vox_adapt,
)
from .kaldi_setup import BASE

_KEY = "speaker-{:06d}"
_UTT = _KEY.format(1)
_MODES = {
    "en": (
        "lm3",
        "books",
        "direct",
        "hl",
        "ensemble",
        "scaled",
        "expanded",
        "fourgram",
        "single",
        "compact",
    ),
    "zh": (
        "lm3",
        "words",
        "dense",
        "direct",
        "hl",
        "ensemble",
        "scaled",
        "gated",
        "news",
        "charlm",
        "blend",
    ),
}


def _validate(wav):
    try:
        with wave.open(str(wav), "rb") as f:
            if f.getparams()[:3] != (1, 2, 16000) or f.getcomptype() != "NONE":
                raise ValueError("Expected a mono 16 kHz PCM16 WAV")
            if f.getnframes() == 0:
                raise ValueError("Empty WAV")
            f.setpos(f.getnframes() - 1)
            if len(f.readframes(1)) != 2:
                raise ValueError("Truncated WAV")
    except (wave.Error, EOFError) as exc:
        raise ValueError("Expected a mono 16 kHz PCM16 WAV") from exc


def _stage(work, source, recordings, lm):
    """Share only recipe/model inputs. All feature and decoder outputs are private."""
    graph = "lm3" if lm in kaldi_rescore.LMS else lm
    model = Path("exp/sat")
    graphdir = model / f"graph_{graph}"
    if not (source / graphdir / "HCLG.fst").is_file():
        raise FileNotFoundError(f"Missing trained decoding graph: {source / graphdir}")
    (work / model).mkdir(parents=True)
    data = work / "data/listen"
    data.mkdir(parents=True)
    inputs = [Path(p) for p in ("path.sh", "utils", "steps", "conf")]
    inputs.extend(
        model / p
        for p in ("tree", "final.mdl", "final.alimdl", "final.mat", "splice_opts", "cmvn_opts")
    )
    inputs.append(graphdir)
    if lm in kaldi_rescore.LMS:
        inputs.extend((Path("data/lang_lm3"), Path(f"data/lang_{lm}")))
    for part in inputs:
        (work / part).symlink_to((source / part).resolve(strict=True))
    # Keep user filenames, including spaces or shell metacharacters, out of recipe commands.
    with (data / "wav.scp").open("w") as scp:
        for key, wav in recordings.items():
            (work / f"{key}.wav").symlink_to(wav)
            scp.write(f"{key} {key}.wav\n")
    (data / "utt2spk").write_text("".join(f"{key} speaker\n" for key in recordings))
    (data / "spk2utt").write_text(f"speaker {' '.join(recordings)}\n")
    return graph, work / graphdir / "words.txt"


def _ensemble(work, source, lang, recordings, *, mode="ensemble", voxforge=None, cache=None):
    def search(root):
        # With more audio the full affine transform can use the shared statistics.
        options = {}
        if len(recordings) == 1 and (root / "exp/sat/graph_direct/basis.mat").is_file():
            options["basis"] = True
        kaldi_decode.decode(root, "sat", "direct", "listen", sat=True, **options)

    _stage(work, source, recordings, "direct")
    kaldi_recipe.features(work, lang, "listen", 1)
    search(work)
    if mode in ("charlm", "blend"):
        (work / kaldi_charlm.OLD).symlink_to((source / kaldi_charlm.OLD).resolve(strict=True))
        if mode == "blend":
            tree = source.parent.parent / "tree/zh"
            other = work.parent / "tree"
            _stage(other, tree, recordings, "direct")
            (other / kaldi_charlm.OLD).symlink_to((tree / kaldi_charlm.OLD).resolve(strict=True))
            for part in ("data/listen/feats.scp", "data/listen/cmvn.scp"):
                (other / part).symlink_to((work / part).resolve(strict=True))
            search(other)
            return kaldi_charlm.blend(work, other, "listen", cache)
        return kaldi_charlm.predict(work, "listen", cache)
    if mode == "gated":
        return kaldi_gate.predict(work, "listen")
    if mode == "news":
        for part in ("exp/sat/graph_words", "data/lang_words"):
            (work / part).symlink_to((source / part).resolve(strict=True))
        kaldi_decode.decode(work, "sat", "words", "listen", sat=True)
        return kaldi_news.predict(work, "listen")
    scaled = mode in ("scaled", "expanded", "fourgram")
    if scaled and lang == "zh":
        return kaldi_scaled.predict(work, "listen", lang)
    if lang == "en":
        target = (
            "fourgram"
            if mode in ("fourgram", "single", "compact")
            else "full"
            if scaled
            else "large"
        )
        for part in ("data/lang_books", f"data/lang_{target}"):
            (work / part).symlink_to((source / part).resolve(strict=True))
        if mode == "compact":
            return kaldi_full.gated(work, "listen")
        if target == "fourgram":
            kaldi_full.rescore(work, "listen", fourgram=True)
            if mode == "single":
                return kaldi_full.single(work, "listen")
        else:
            (kaldi_full if scaled else kaldi_large).rescore(work, "listen")
        voxforge = voxforge or source.parent / "voxforge"
        (work.parent / "voxforge").symlink_to(voxforge.resolve(strict=True))
        kaldi_vox.decode(work, "listen")
        if scaled:
            kaldi_vox_adapt.decode(work, "listen")
            if mode == "fourgram":
                with kaldi_fusion.session(work, "listen") as engine:
                    return engine.blend(kaldi_fusion.fourgram_sources(work))
            return kaldi_scaled.predict(work, "listen", lang)
        return kaldi_fusion.predict(work, "listen", large=True)

    for part in ("exp/sat/graph_lm3", "exp/sat/graph_words", "data/lang_lm3", "data/lang_dense"):
        (work / part).symlink_to((source / part).resolve(strict=True))
    for graph in ("lm3", "words"):
        kaldi_decode.decode(work, "sat", graph, "listen", sat=True)
    kaldi_rescore.rescore(work, "sat", "listen", lm="dense")
    return kaldi_compare.combine(
        kaldi_compare.predict(work, lang, "listen", "direct"),
        kaldi_compare.predict(work, lang, "listen", "words", (15, 0, 0)),
        kaldi_compare.predict(work, lang, "listen", "dense", (12, -0.5, 0)),
    )


def _heuristic(work, source, lang, recordings):
    lm = "dense" if lang == "zh" else "books"
    _stage(work, source, recordings, lm)
    kaldi_recipe.features(work, lang, "listen", 1)
    kaldi_decode.decode(work, "sat", "lm3", "listen", sat=True)
    kaldi_rescore.rescore(work, "sat", "listen", lm=lm)
    if lang == "zh":
        for path in ("exp/sat/graph_words", "data/lang_words"):
            (work / path).symlink_to((source / path).resolve(strict=True))
        kaldi_decode.decode(work, "sat", "words", "listen", sat=True)
        return kaldi_context.predict(work, "listen")
    # The VoxForge decoder finds the checked cache next to its recipe root.
    # Keep the transient decode directory private, even for concurrent requests.
    (work.parent / "voxforge").symlink_to((source.parent / "voxforge").resolve(strict=True))
    kaldi_vox.decode(work, "listen")
    return kaldi_fusion.predict(work, "listen")


def transcribe(lang, wav, **options):
    """Decode WAV without creating a transcript or a decode directory in the trained recipe."""
    return transcribe_batch(lang, [wav], **options)[0]


def transcribe_batch(
    lang, wavs, *, base=BASE, lm="lm3", lmwt=12, wip=0, mbr=False, temperature=1, system=None
):
    """Decode one speaker's recordings in input order. All clips inform each transform."""
    if lm not in _MODES.get(lang, ()):
        raise ValueError(f"Unsupported language and recognizer combination {lang!r}, {lm!r}")
    selectable = {
        "charlm": kaldi_mandarin.SYSTEMS,
        "blend": kaldi_charlm.BLEND_SYSTEMS,
        "expanded": ("scale", "wide", "deep"),
        "fourgram": ("tree", "scale", "wide", "deep"),
        "single": ("wide", "deep"),
        "compact": ("deep",),
    }
    if system is not None and system not in selectable.get(lm, ()):
        raise ValueError("Unsupported acoustic model for this recognizer")
    if not all(map(math.isfinite, (lmwt, wip, temperature))) or lmwt <= 0 or temperature <= 0:
        raise ValueError("Expected positive finite lmwt and temperature, and finite wip")
    if not mbr and temperature != 1:
        raise ValueError("--temperature requires --mbr")
    if lm in ("hl", "ensemble", "scaled", "gated", "news", *selectable) and (
        mbr or lmwt != 12 or wip != 0
    ):
        raise ValueError("Combined systems use fixed decoder settings")
    if isinstance(wavs, (str, Path)):
        raise TypeError("Expected a sequence of WAVs from one speaker")
    recordings = {_KEY.format(i): Path(wav).resolve(strict=True) for i, wav in enumerate(wavs, 1)}
    if not recordings or (len(recordings) > 1 and lm not in ("compact", "blend", "charlm")):
        raise ValueError("Expected one WAV or a same-speaker batch for compact, blend or charlm")
    for wav in recordings.values():
        _validate(wav)
    with TemporaryDirectory(prefix="kaldi-listen-") as temp:
        work = Path(temp) / lang
        if lm in ("expanded", "fourgram", "single", "compact"):
            source = kaldi_full.english_root(
                base, system or {"single": "wide", "compact": "deep"}.get(lm, "scale")
            )
            rows = _ensemble(
                work, source, lang, recordings, mode=lm, voxforge=Path(base) / "voxforge"
            )
        elif lm in ("scaled", "gated", "news", "charlm", "blend"):
            default = "wide" if lm == "blend" else kaldi_scaled.SYSTEM[lang]
            source = Path(base) / (system or default) / lang
            # Resolve the character LM alongside this model, including external packages.
            cache = Path(base).absolute().parent / "asr/kaldi_charlm"
            rows = _ensemble(work, source, lang, recordings, mode=lm, cache=cache)
        elif lm == "ensemble":
            rows = _ensemble(work, Path(base) / lang, lang, recordings)
        elif lm == "hl":
            rows = _heuristic(work, Path(base) / lang, lang, recordings)
        else:
            graph, word_table = _stage(work, Path(base) / lang, recordings, lm)
            kaldi_recipe.features(work, lang, "listen", 1)
            hyp = kaldi_decode.decode(work, "sat", graph, "listen", sat=True, lmwt=lmwt, wip=wip)
            directory = hyp.parent
            if lm in kaldi_rescore.LMS:
                directory = kaldi_rescore.rescore(work, "sat", "listen", lm=lm)
                if not mbr:
                    hyp = kaldi_decode.decode(
                        work, "sat", lm, "listen", reuse=True, lmwt=lmwt, wip=wip
                    )
            if mbr:
                hyp = kaldi_mbr.decode(directory, lmwt=lmwt, wip=wip, temperature=temperature)
            rows = kaldi_score.transcripts(word_table, hyp)
        if rows.keys() != recordings.keys():
            raise ValueError("Expected one listen hypothesis for each recording")
        join = ("" if lang == "zh" else " ").join
        return [join(rows[key]) for key in recordings]


@contextmanager
def diagnostics():
    """Hide inherited Kaldi output in a single-process CLI, replaying logs on failure."""
    with TemporaryFile() as log:
        stdout, stderr = os.dup(1), os.dup(2)
        try:
            try:
                os.dup2(log.fileno(), 1)
                os.dup2(log.fileno(), 2)
                yield
            finally:
                for original, fd in ((stdout, 1), (stderr, 2)):
                    os.dup2(original, fd)
                    os.close(original)
        except Exception:
            log.seek(0)
            sys.stderr.write(log.read().decode(errors="replace"))
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lang", choices=("zh", "en"))
    parser.add_argument("wav", type=Path)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument(
        "--system", help="Acoustic fit for charlm, blend, expanded, fourgram, single or compact"
    )
    parser.add_argument(
        "--lm",
        choices=sorted(set().union(*_MODES.values())),
        default="lm3",
    )
    parser.add_argument("--lmwt", type=float, default=12, help="Inverse acoustic scale")
    parser.add_argument("--wip", type=float, default=0, help="Word insertion penalty")
    parser.add_argument("--mbr", action="store_true", help="Minimum Bayes risk decoding")
    parser.add_argument("--temperature", type=float, default=1, help="MBR posterior temperature")
    args = parser.parse_args()
    try:
        with diagnostics():
            text = transcribe(**vars(args))
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
    print(text)


if __name__ == "__main__":
    main()
