#!/usr/bin/env bash
# Run from a language workspace created by kaldi_setup. All supervision
# comes from data/train. Only the four conventional HMM stages run here.
set -eo pipefail
source ./path.sh
nj=${1:-6}
[[ $nj =~ ^[1-9][0-9]*$ ]] || { echo 'Expected a positive job count' >&2; exit 2; }
cmd="run.pl --max-jobs-run $nj"

run_stage() {
    local folder=$1
    shift
    local done_file=exp/$folder/.complete
    if [[ -s $done_file && -s exp/$folder/final.mdl ]]; then
        if [[ $(cat "$done_file") != "$*" ]]; then
            echo "Different command in $done_file. Use a fresh workspace." >&2
            exit 2
        fi
        return
    fi
    echo "Starting $folder $(date)"
    "$@"
    test -s exp/$folder/final.mdl
    printf '%s\n' "$*" > "$done_file"
    echo "Done $folder $(date)"
}

run_stage mono steps/train_mono.sh --cmd "$cmd" --nj "$nj" \
    --num-iters 28 --max-iter-inc 20 --totgauss 1200 data/train data/lang exp/mono
run_stage mono_ali steps/align_si.sh --cmd "$cmd" --nj "$nj" \
    data/train data/lang exp/mono exp/mono_ali
run_stage tri1 steps/train_deltas.sh --cmd "$cmd" --num-iters 22 --max-iter-inc 15 \
    --realign-iters '6 12 18' 900 5000 data/train data/lang exp/mono_ali exp/tri1
run_stage tri1_ali steps/align_si.sh --cmd "$cmd" --nj "$nj" \
    data/train data/lang exp/tri1 exp/tri1_ali
run_stage tri2 steps/train_lda_mllt.sh --cmd "$cmd" --num-iters 24 --max-iter-inc 16 \
    --realign-iters '7 14 20' --splice-opts '--left-context=3 --right-context=3' \
    1200 8000 data/train data/lang exp/tri1_ali exp/tri2
run_stage tri2_ali steps/align_fmllr.sh --cmd "$cmd" --nj "$nj" \
    data/train data/lang exp/tri2 exp/tri2_ali
run_stage sat steps/train_sat.sh --cmd "$cmd" --num-iters 25 --max-iter-inc 18 \
    --realign-iters '7 14 21' 1300 10000 data/train data/lang exp/tri2_ali exp/sat
