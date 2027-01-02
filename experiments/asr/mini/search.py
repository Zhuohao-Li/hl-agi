"""Single-utterance GMM search using only the prepared Kaldi binaries and models."""

import os
import subprocess
import wave


def environment(cache):
    return dict(
        os.environ,
        PATH=f"{cache / 'native/bin'}:/usr/bin:/bin",
        LC_ALL="C",
        OPENBLAS_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
        OMP_NUM_THREADS="1",
    )


# Paths in Kaldi table specifiers must be private, plain names. No user-supplied
# string is interpolated into the shell or a Kaldi input table.
_SEARCH = r"""
set -eo pipefail
sat=exp/sat
g=$sat/graph_direct
align=$sat/final.alimdl
model=$sat/final.mdl
out=$sat/decode_direct_listen
mkdir "$out" "$out.si"
echo 1 >"$out/num_jobs"
echo 1 >"$out.si/num_jobs"
echo 'speaker-000001 clip.wav' >wav.scp
echo 'speaker-000001 speaker' >utt2spk
echo 'speaker speaker-000001' >spk2utt

# Preserve the recipe's feature quantization and separate pitch processing.
compute-mfcc-feats --config=conf/mfcc.conf scp:wav.scp ark:mfcc
if [ "$1" = zh ]; then
    compute-kaldi-pitch-feats --config=conf/pitch.conf scp:wav.scp ark:- |
        process-kaldi-pitch-feats ark:- ark:pitch
    paste-feats --length-tolerance=2 ark:mfcc ark,s,cs:pitch ark:raw
else
    mv mfcc raw
fi
copy-feats --compress=true ark:raw ark,scp:feats,feats.scp
compute-cmvn-stats --spk2utt=ark:spk2utt scp:feats.scp ark,scp:cmvn,cmvn.scp
apply-cmvn --utt2spk=ark:utt2spk scp:cmvn.scp scp:feats.scp ark:- |
    splice-feats --left-context=3 --right-context=3 ark:- ark:- |
    transform-feats $sat/final.mat ark:- ark:base

scale=--acoustic-scale=0.083333
silence=$(cat "$g/phones/silence.csl")
decode() {
    gmm-latgen-faster "$scale" --allow-partial=true --word-symbol-table=$g/words.txt "$@"
}
posteriors() {
    lattice-to-post "$scale" ark:- ark:- |
        weight-silence-post 0.01 "$silence" "$1" ark:- ark:-
}
fit() {
    gmm-est-basis-fmllr$1 --size-scale=0.2 --fmllr-min-count=60 --spk2utt=ark:spk2utt \
        $model $g/basis.mat "ark:$2" ark,s,cs:- "ark:$3"
}
adapt() {
    transform-feats --utt2spk=ark:utt2spk ark:$out/trans.1 ark:base ark:adapted
}

# Estimate the first speaker transform from the unadapted alignment lattice.
decode --max-active=2000 --beam=10 --lattice-beam=6 \
    $align $g/HCLG.fst ark:base ark:- | gzip -c >"$out.si/lat.1.gz"
gzip -dc "$out.si/lat.1.gz" | posteriors $align |
    gmm-post-to-gpost $align ark:base ark:- ark:- | fit -gpost base "$out/trans.1"
adapt
decode --max-active=7000 --beam=13 --lattice-beam=7 --determinize-lattice=false \
    $model $g/HCLG.fst ark:adapted ark:states

# Each update fits a residual and composes it with the previous affine map.
rescore() {
    gmm-rescore-lattice $model ark:states ark:adapted ark:-
}
refine() {
    lattice-determinize-pruned "$scale" --beam=4 ark:- ark:- |
        posteriors $model | fit '' adapted delta
    compose-transforms --b-is-affine=true ark:delta ark:$out/trans.1 ark:new
    mv new "$out/trans.1"
    adapt
}
refine <states
if [ -f "$g/refine" ]; then
    rescore | refine
fi
rescore | lattice-determinize-pruned "$scale" --beam=7 ark:- ark:- | gzip -c >"$out/lat.1.gz"
"""


def search(cache, lang, wav, work):
    """Decode one WAV in a private, empty work directory and return its lattice folder."""
    roots = {"en": "variants/en/deep/expand", "zh": "context/zh"}
    if lang not in roots:
        raise ValueError("Choose en or zh")
    source = cache / "kaldi" / roots[lang]
    try:
        with wave.open(str(wav), "rb") as audio:
            n = audio.getnframes()
            if audio.getparams()[:3] != (1, 2, 16000) or not n:
                raise ValueError("Expected a nonempty 16 kHz mono PCM16 WAV")
            audio.setpos(n - 1)
            if len(audio.readframes(1)) != 2:
                raise ValueError("Truncated WAV")
    except (wave.Error, EOFError) as exc:
        raise ValueError("Invalid WAV") from exc
    (work / "clip.wav").symlink_to(wav)
    (work / "conf").symlink_to(source / "conf")
    sat = work / "exp/sat"
    sat.mkdir(parents=True)
    for name in ("final.mat", "final.mdl", "final.alimdl", "graph_direct"):
        (sat / name).symlink_to(source / "exp/sat" / name)
    subprocess.run(
        ["/bin/bash", "-c", _SEARCH, "search", lang],
        env=environment(cache),
        cwd=work,
        stderr=subprocess.PIPE,
        check=True,
    )
    return sat / "decode_direct_listen"
