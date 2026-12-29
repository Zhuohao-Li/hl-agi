#!/usr/bin/env bash
# From the repository root, after preparing ASR caches. Every stage fails closed.
set -eo pipefail

asr() { local module=$1; shift; .venv/bin/python -m "experiments.asr.kaldi_$module" "$@"; }

train_models() {
    asr setup
    for lang in zh en; do
        asr recipe "$lang" prepare --nj 6
        asr recipe "$lang" train --nj 6
    done
}

build_graphs() {
    for spec in zh:lm3 zh:words zh:dense en:lm3 en:books; do
        lang=${spec%:*}
        lm=${spec#*:}
        asr recipe "$lang" grammar --lm "$lm"
        asr recipe "$lang" graph --lm "$lm"
    done
    asr large
}

decode_split() {
    local split=$1 lang root lm nj=5 alt=4
    if [[ $split == dev ]]; then
        nj=1
        alt=1
    fi
    if [[ $split == check ]]; then asr checkset; fi
    for lang in zh en; do
        root=.cache/kaldi/$lang
        case $split in
            holdout_spk|fresh_spk) asr data "$lang" "$root" --split "${split%_spk}" --by-speaker ;;
            holdout|fresh) asr data "$lang" "$root" --split "$split" ;;
            dev|check) ;;
            *) echo "Unknown split $split" >&2; exit 2 ;;
        esac
        if [[ $split != dev ]]; then asr recipe "$lang" features --split "$split" --nj "$nj"; fi
        for lm in lm3 direct; do
            asr decode "$root" sat "$lm" "$split" --sat --nj "$nj"
        done
        if [[ $lang == zh ]]; then
            asr rescore "$root" sat "$split" --lm dense
            asr decode "$root" sat words "$split" --sat --nj "$alt"
        else
            asr rescore "$root" sat "$split"
            asr large --split "$split"
            asr vox "$root" "$split" --nj "$alt"
            asr vox_adapt "$root" "$split" --nj 5
        fi
    done
}

score_all() {
    local out=runs/kaldi
    mkdir -p "$out"
    asr compare dev --sweep > "$out/kaldi-grid.csv"
    for split in dev holdout fresh check; do
        asr compare "$split" --extended > "$out/kaldi-$split.csv"
    done
    for split in holdout fresh; do
        asr compare "$split" --extended --isolated > "$out/kaldi-$split-isolated.csv"
    done
}

case ${1:-} in
    train) train_models ;;
    graphs) build_graphs ;;
    decode)
        shift
        if [[ $# -eq 0 ]]; then set -- dev holdout_spk fresh_spk holdout fresh check; fi
        for part in "$@"; do decode_split "$part"; done ;;
    score) score_all ;;
    *) echo "Usage: bash $0 train|graphs|decode [SPLIT ...]|score" >&2; exit 2 ;;
esac
