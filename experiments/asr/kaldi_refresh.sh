#!/usr/bin/env bash
# Warm-start the enlarged training set after steps/align_fmllr.sh.
# Keep the state tree and transition probabilities fixed so the existing
# decoding graphs remain exact. Update means, variances and mixture weights.
set -eo pipefail
source ./path.sh
src=exp/ali
dest=exp/sat
jobs=$(cat "$src/num_jobs")
target=${1:-22008}
[[ $# -le 1 && $target =~ ^[1-9][0-9]*$ ]] || exit 2
[[ $jobs =~ ^[1-9][0-9]*$ ]]
test -s train.sha256
test ! -e "$dest/final.mdl" || { echo "Existing SAT fit. Use a new workspace." >&2; exit 2; }
for item in tree final.mdl final.mat phones.txt; do
    cmp "$src/$item" "exp/seed/$item"
done
mkdir -p "$dest"
cp "$src/tree" "$dest/tree"
cp "$src/final.mdl" "$dest/1.mdl"
cp "$src/final.occs" "$dest/1.occs"
for ((j=1; j<=jobs; j++)); do
    for name in ali.$j.gz fsts.$j.gz; do
        test -s "$src/$name"
        cp "$src/$name" "$dest/$name"
    done
    test -s "$src/trans.$j"
done
# The upstream initialization (even --train-tree false) would erase the
# existing GMM. Start at pass 1 with copied alignments and training graphs.
# Apply the same update mask to both the adapted and alignment models.
[[ $(grep -c 'gmm-est --power=' steps/train_sat.sh) == 2 ]] || {
    echo "Unsupported version of steps/train_sat.sh" >&2; exit 2;
}
initial=$(gmm-info "$src/final.mdl" | awk '/number of gaussians/{print $NF}')
[[ $initial =~ ^[1-9][0-9]*$ ]]
((target >= initial)) || { echo "Requested a smaller GMM than the seed." >&2; exit 2; }
sed 's/gmm-est --power=/gmm-est --update-flags=mvw --power=/' steps/train_sat.sh > "$dest/refresh.sh"
bash "$dest/refresh.sh" --stage 1 --train-tree false --cmd "run.pl --max-jobs-run $jobs" \
    --num-iters 12 --max-iter-inc 6 --realign-iters '4 9' --fmllr-iters '3 7' \
    "$initial" "$target" data/train data/lang "$src" "$dest"
copy-transition-model exp/seed/final.mdl "$dest/seed.transitions"
for model in final.mdl final.alimdl; do
    copy-transition-model "$dest/$model" "$dest/$model.transitions"
    cmp "$dest/seed.transitions" "$dest/$model.transitions"
done
cmp exp/seed/tree "$dest/tree"
for graph in exp/seed/graph_*; do
    test -s "$graph/HCLG.fst"
    ln -s "../seed/${graph##*/}" "$dest/"
done
cp train.sha256 "$dest/.complete"
