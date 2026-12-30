"""Unsupervised SAT replay for an explicitly supplied same-speaker WAV history.

python -m experiments.asr.kaldi_causal zh current.wav --history older.wav recent.wav
No history is loaded implicitly. Each request is independent and returns only
the current transcript. This is causal between utterances, not within a WAV.
--fourgram replaces the LM only on the final direct lattice, after adaptation.
"""

import argparse
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from . import kaldi_charlm, kaldi_full, kaldi_mbr
from .kaldi_score import transcripts
from .kaldi_setup import BASE


def acoustic_root(base, lang, system, *, fourgram=False):
    """Resolve a direct graph without silently falling back to the pilot model."""
    options = {
        "en": ("scale", "tree", "wide", "deep"),
        "zh": ("scale", "tree", "wide", "corpus", "context"),
    }
    if system not in options.get(lang, ()):
        raise ValueError("Unsupported acoustic model for this language")
    if lang == "en" and (fourgram or system == "deep"):
        return kaldi_full.english_root(base, system)
    return Path(base) / system / lang


# Use the same compressed MFCCs (plus pitch for Mandarin) as the training recipe.
_FEATURES = """
compute-mfcc-feats --config="$root/conf/mfcc.conf" scp:wav.scp ark:mfcc
if [[ $2 == zh ]]; then
    compute-kaldi-pitch-feats --config="$root/conf/pitch.conf" scp:wav.scp ark:- |
        process-kaldi-pitch-feats ark:- ark:pitch
    paste-feats --length-tolerance=2 ark:mfcc ark:pitch ark:- |
        copy-feats --compress=true ark:- "ark,scp:$PWD/f.ark,feats.scp"
else
    copy-feats --compress=true ark:mfcc "ark,scp:$PWD/f.ark,feats.scp"
fi
"""

# The speaker key for every estimate is the CURRENT utterance ID. Each row
# of 'prefix' lists just that speaker's already available clips, oldest first.
# Kaldi needs random access to the shared features and posteriors since a past
# clip can contribute to more than one transform. No reference alignments.
_ACOUSTIC = """
m="$root/exp/sat"
g="$m/graph_direct"
ac=0.083333
compute-cmvn-stats --spk2utt=ark:prefix scp:selected ark:stats
apply-cmvn $(<"$m/cmvn_opts") ark:stats scp:selected ark:- |
    splice-feats $(<"$m/splice_opts") ark:- ark:- |
    transform-feats "$m/final.mat" ark:- ark,scp:si,si.scp
speech_posteriors() {
    lattice-to-post --acoustic-scale=$ac ark:- ark:- |
        weight-silence-post 0.01 "$(<"$g/phones/silence.csl")" "$1" ark:- "$2"
}
gmm-latgen-faster --acoustic-scale=$ac --allow-partial=true --beam=10 --max-active=2000 \
    --lattice-beam=6 "$m/final.alimdl" "$g/HCLG.fst" ark:si ark:- |
    speech_posteriors "$m/final.alimdl" ark:- |
    gmm-post-to-gpost "$m/final.alimdl" ark:si ark:- ark,scp:gp,gp.scp
gmm-est-fmllr-gpost --spk2utt=ark:prefix "$m/final.mdl" scp:si.scp scp:gp.scp ark:first
transform-feats ark:first ark:si ark,scp:adapt,adapt.scp
gmm-latgen-faster --acoustic-scale=$ac --allow-partial=true --beam=13 --max-active=7000 \
    --lattice-beam=7 --determinize-lattice=false "$m/final.mdl" "$g/HCLG.fst" ark:adapt ark:lat
lattice-determinize-pruned --acoustic-scale=$ac --beam=4 ark:lat ark:- |
    speech_posteriors "$m/final.mdl" ark,scp:post,post.scp
gmm-est-fmllr --spk2utt=ark:prefix "$m/final.mdl" scp:adapt.scp scp:post.scp ark:- |
    compose-transforms --b-is-affine=true ark:- ark:first ark:- |
    transform-feats ark:- ark:si ark:final
gmm-rescore-lattice "$m/final.mdl" ark:lat ark:final ark:- |
    lattice-determinize-pruned --acoustic-scale=$ac --beam=7 ark:- ark:- |
"""
_DECODE = _ACOUSTIC + "    lattice-mbr-decode --acoustic-scale=0.0833333333333 ark:- ark,t:hyp\n"
_LATTICE = _ACOUSTIC + "    gzip -c > lat.1.gz\n"


def _run(work, root, script, *args):
    command = 'set -eo pipefail\nroot=$1\nsource "$root/path.sh" >&2\n' + script
    result = subprocess.run(
        ["bash", "-c", command, "causal", Path(root).resolve(), *args],
        cwd=work,
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    if result.returncode:
        raise RuntimeError(result.stdout[-3000:].decode(errors="replace"))


def _prefixes(groups):
    result = {}
    for group in groups:
        if isinstance(group, str) or not 1 <= len(group) <= 3:
            raise ValueError("Supply one to three ordered IDs per speaker")
        for i, key in enumerate(group):
            if not isinstance(key, str) or key in result or key.split() != [key]:
                raise ValueError("Invalid or duplicate utterance ID")
            result[key] = group[: i + 1]
    if not result:
        raise ValueError("Explicit speaker groups required")
    return result


def _rescore(root, work, lang):
    """Make a one-shard recipe in the request's temporary directory."""
    direct = work / "exp/sat/decode_direct_causal"
    direct.mkdir(parents=True)
    (work / "lat.1.gz").replace(direct / "lat.1.gz")
    (direct / "num_jobs").write_text("1\n")
    if lang == "zh":
        archive = kaldi_charlm.rescore(root, direct, work / "fourgram.ark")
        return kaldi_charlm.decode(root, archive, lmwt=18, temperature=1.5)

    # kaldi_full writes its rescored shards under the recipe root. Link only
    # the static inputs into our private root, never an existing decode directory.
    words = "exp/sat/graph_direct/words.txt"
    for part in ("path.sh", words, "data/lang_books", "data/lang_fourgram"):
        target = work / part
        target.parent.mkdir(parents=True, exist_ok=True)
        target.symlink_to((root / part).resolve(strict=True))
    directory = kaldi_full.rescore(work, "causal", fourgram=True)
    return transcripts(work / words, kaldi_mbr.decode(directory, lmwt=18))


def decode(
    root: Path, feats_scp: Path, groups, *, lang=None, fourgram=False
) -> dict[str, list[str]]:
    """Decode explicitly ordered groups of 1–3 same-speaker IDs from an absolute feature SCP."""
    if fourgram and lang not in ("zh", "en"):
        raise ValueError("Four-gram rescoring requires zh or en")
    prefix = _prefixes(groups)
    rows = {}
    for line in Path(feats_scp).read_text().splitlines():
        key, location = line.split(maxsplit=1)
        if key in prefix:
            if key in rows or not location.startswith("/") or location.rstrip().endswith("|"):
                raise ValueError("Expected unique IDs with absolute feature locations")
            rows[key] = location
    if rows.keys() != prefix.keys():
        raise ValueError("Missing features for a requested utterance")
    with TemporaryDirectory(prefix="kaldi-causal-") as tmp:
        work = Path(tmp)
        (work / "selected").write_text("".join(f"{k} {rows[k]}\n" for k in prefix))
        (work / "prefix").write_text("".join(f"{k} {' '.join(v)}\n" for k, v in prefix.items()))
        _run(work, root, _LATTICE if fourgram else _DECODE)
        if fourgram:
            output = _rescore(Path(root), work, lang)
        else:
            output = transcripts(Path(root) / "exp/sat/graph_direct/words.txt", work / "hyp")
    if output.keys() != prefix.keys():
        raise ValueError("Incomplete causal decode")
    return output


def transcribe(lang, wav, *, history=(), base=BASE, system="scale", fourgram=False):
    """Use at most two earlier clips from this speaker, supplied in chronological order."""
    from .kaldi_listen import _validate

    if lang not in ("en", "zh") or len(history) > 2:
        raise ValueError("Expected en or zh and up to two earlier recordings")
    files = [Path(path).resolve(strict=True) for path in (*history, wav)]
    if len(set(files)) != len(files):
        raise ValueError("Recordings must be distinct")
    root = acoustic_root(base, lang, system, fourgram=fourgram)
    with TemporaryDirectory(prefix="kaldi-audio-") as tmp:
        work = Path(tmp)
        keys = []
        for i, path in enumerate(files):
            _validate(path)
            key = f"clip-{i}"
            (work / f"{key}.wav").symlink_to(path)
            keys.append(key)
        (work / "wav.scp").write_text("".join(f"{k} {k}.wav\n" for k in keys))
        _run(work, root, _FEATURES, lang)
        output = decode(root, work / "feats.scp", [keys], lang=lang, fourgram=fourgram)
    return ("" if lang == "zh" else " ").join(output[keys[-1]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lang", choices=("zh", "en"))
    parser.add_argument("wav", type=Path)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--system", default="scale", help="Acoustic fit for direct decoding")
    parser.add_argument("--fourgram", action="store_true", help="Rescore the final lattice only")
    parser.add_argument(
        "--history",
        type=Path,
        action="extend",
        nargs="+",
        default=[],
        help="At most two prior WAVs of the same speaker, oldest first",
    )
    print(transcribe(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()
