#!/usr/bin/env bash
# Called by kaldi_tree.py in an isolated training workspace.
set -eo pipefail
source ./path.sh
schedule=
adapted=(--num-iters 17 --max-iter-inc 11 --realign-iters '6 13' --fmllr-iters '3 8 12')
if [[ $1 == --short ]]; then
    [[ $# == 6 ]] || exit 2
    shift
    schedule=" short-v1"
    lda=(--num-iters 16 --max-iter-inc 10 --mllt-iters '2 5 9' --realign-iters '6 12')
    sat=(--num-iters 18 --max-iter-inc 12 --fmllr-iters '2 5 10' --realign-iters '6 13')
elif [[ $1 == --large-sat ]]; then
    [[ $# == 4 && -f .sat-only ]] || exit 2
    shift
    schedule=" large-sat-v1"
    adapted=(--num-iters 26 --max-iter-inc 19 --realign-iters '7 14 21' --fmllr-iters '3 6 12 18')
else
    # Preserve the existing budget stamp for standard and SAT-only runs.
    lda=(--num-iters 24 --max-iter-inc 16 --realign-iters '7 14 20')
    sat=(--num-iters 25 --max-iter-inc 18 --realign-iters '7 14 21')
fi
[[ ( $# == 3 && -f .sat-only ) || ( $# == 5 && ! -f .sat-only ) ]] || exit 2
nj=$(cat exp/ali/num_jobs)
for number in "$@" "$nj"; do
    [[ $number =~ ^[1-9][0-9]*$ ]] || exit 2
done
test -s train.sha256
cmd="run.pl --max-jobs-run $1"

# A stage is visible to downstream consumers only after all its shards finish.
# A failed attempt retains the temporary logs. A retry can change concurrency.
stage() {
    local target=$1 work j
    shift
    if [[ -e $target ]]; then
        cmp train.sha256 "$target/.complete"
        cmp exp/budgets "$target/budgets"
        test -s "$target/final.mdl"
        return
    fi
    work=$(mktemp -d "$target.XXXXXX")
    echo "Training $target in $work $(date)"
    "$@" "$work"
    for file in tree final.mdl final.mat; do
        test -s "$work/$file"
    done
    if [[ $target == exp/sat ]]; then
        test -s "$work/final.alimdl"
    fi
    for ((j=1; j<=nj; j++)); do
        test -s "$work/ali.$j.gz"
        if [[ $target != exp/tri2 ]]; then
            test -s "$work/trans.$j"
        fi
    done
    cp train.sha256 "$work/.complete"
    cp exp/budgets "$work/budgets"
    mv "$work" "$target"
}

budgets="${*:2}$schedule"
if [[ -f exp/budgets ]]; then
    [[ $(cat exp/budgets) == "$budgets" ]] || {
        echo "Different tree budgets. Use a fresh --name." >&2; exit 2;
    }
else
    echo "$budgets" > exp/budgets
fi

context="--context-width=3 --central-position=1"
if [[ -f .sat-only ]]; then
    test -s exp/ali/final.mat && test -s exp/ali/splice_opts || exit 2
    for ((j=1; j<=nj; j++)); do test -s "exp/ali/trans.$j"; done
    stage exp/sat steps/train_sat.sh --cmd "$cmd" --train-tree true --context-opts "$context" \
        "${adapted[@]}" \
        "$2" "$3" data/train data/lang exp/ali
    exit 0
fi
stage exp/tri2 steps/train_lda_mllt.sh --cmd "$cmd" --train-tree true --context-opts "$context" \
    "${lda[@]}" --splice-opts '--left-context=3 --right-context=3' "$2" "$3" data/train data/lang exp/ali
# Only the freshly compiled training graphs have the right transition IDs.
stage exp/tri2_ali steps/align_fmllr.sh --cmd "$cmd" --nj "$nj" --use-graphs true \
    data/train data/lang exp/tri2
stage exp/sat steps/train_sat.sh --cmd "$cmd" --train-tree true --context-opts "$context" \
    "${sat[@]}" "$4" "$5" data/train data/lang exp/tri2_ali
