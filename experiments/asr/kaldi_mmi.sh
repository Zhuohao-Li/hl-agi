#!/usr/bin/env bash
# Run from a refreshed en/zh workspace: bash .../kaldi_mmi.sh [max-parallel-jobs]
# Keep SAT's alignment and adaptation models for decoding. Use the boosted
# GMM only as the final acoustic model in steps/decode_fmllr.sh.
set -eo pipefail
source ./path.sh
src=exp/sat
dest=exp/mmi
limit=${1:-3}
nj=$(cat "$src/num_jobs")
[[ $# -le 1 && $limit =~ ^[1-9][0-9]*$ && $nj =~ ^[1-9][0-9]*$ ]] || {
    echo "Expected positive job counts" >&2; exit 2;
}
cmd="run.pl --max-jobs-run $limit"

test -s train.sha256
cmp train.sha256 "$src/.complete"
for file in tree final.mat final.mdl final.alimdl phones.txt; do
    test -s "$src/$file"
done
for ((j=1; j<=nj; j++)); do
    test -s "$src/ali.$j.gz"
    test -s "$src/trans.$j"
    test -s "data/train/split$nj/$j/feats.scp"
done

# Keep the original speaker partitions even when limiting parallelism.
# Kaldi may refresh split directories and writes a unigram G.fst. Isolate
# both operations, including when data/lang points to the seed workspace.
mkdir "$dest"
mkdir "$dest/train"
cp -RL data/train/{text,feats.scp,cmvn.scp,utt2spk,spk2utt,split"$nj"} "$dest/train/"
cp -RL data/lang "$dest/lang"
steps/make_denlats.sh --cmd "$cmd" --nj "$nj" --num-threads 1 \
    --transform-dir "$src" --beam 10 --lattice-beam 5 --max-active 2500 \
    "$dest/train" "$dest/lang" "$src" "$dest/den"
for ((j=1; j<=nj; j++)); do
    test -s "$dest/den/lat.$j.gz"
done
steps/train_mmi.sh --cmd "$cmd" --boost 0.05 --num-iters 4 \
    "$dest/train" "$dest/lang" "$src" "$dest/den" "$dest"

# EBW writes text GMMs. Compare transitions at the same text precision.
test -s "$dest/final.mdl"
cmp "$src/tree" "$dest/tree"
cmp "$src/final.mat" "$dest/final.mat"
for model in sat mmi; do
    copy-transition-model --binary=false "exp/$model/final.mdl" "$dest/$model.transitions"
done
cmp "$dest/sat.transitions" "$dest/mmi.transitions"
for graph in "$src"/graph_*; do
    test -s "$graph/HCLG.fst"
    ln -s "../sat/${graph##*/}" "$dest/"
done
cp train.sha256 "$dest/.complete"
