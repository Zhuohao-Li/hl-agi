"""Single-recording fMLLR basis tests without a Kaldi installation."""

import struct

import numpy as np
import pytest

from experiments.asr import small_adapt as adapt


def _record(key, matrix):
    header = b"\x00BFM " + struct.pack("<BIBI", 4, 40, 4, 41)
    return key.encode() + b" " + header + matrix.astype("<f4").tobytes()


def test_fit_uses_deltas_from_identity_and_keeps_strongest_directions(tmp_path):
    # One deviation per speaker. The weakest direction should disappear.
    (tmp_path / "num_jobs").write_text("2\n")
    for shard in (1, 2):
        with (tmp_path / f"trans.{shard}").open("wb") as f:
            for i in range(shard - 1, 81, 2):
                matrix = np.eye(40, 41)
                matrix.flat[i] -= (i + 1) / 1024
                f.write(_record(str(i), matrix))

    data = adapt.pack(tmp_path)
    assert len(data) == 131_200
    file = tmp_path / "basis.mat"
    adapt.unpack(data, file)
    text = file.read_text()
    assert text.startswith("<BASISFMLLRPARAM> <NUMBASIS> 80 <BASIS>\n")
    assert text.endswith("</BASISFMLLRPARAM>\n")
    rows = [np.fromstring(item.split("]")[0], sep=" ") for item in text.split("[")[1:]]
    assert len(rows) == 80
    np.testing.assert_array_equal(rows, np.eye(81, 1640)[:0:-1])


def test_unpack_renormalizes_without_storing_scales(tmp_path):
    data = bytes([127, 100] + [0] * 1638) * 80
    file = tmp_path / "basis.mat"
    adapt.unpack(data, file)
    first = file.read_text().split("[")[1].split("]")[0]
    row = np.fromstring(first, sep=" ")
    assert np.linalg.norm(row) == pytest.approx(1)
    assert row[1] / row[0] == pytest.approx(100 / 127)
    for invalid in (data[:-1], data + b"x", bytes(len(data)), bytes([128]) + data[1:]):
        with pytest.raises(ValueError):
            adapt.unpack(invalid, file)


def test_preserve_independent_affine_scales(tmp_path):
    directions = np.zeros((80, 1640))
    directions[:, :2] = np.arange(1, 81)[:, None] * np.array([-0.01, 0.005])
    data = adapt.encode(directions)
    assert len(data) == 131_200 + 4 + 80 * 4
    assert data == adapt.encode(-directions)
    file = tmp_path / "basis.mat"
    adapt.unpack(data, file)
    rows = [np.fromstring(s.split("]")[0], sep=" ") for s in file.read_text().split("[")[1:]]
    np.testing.assert_allclose(rows, -directions, atol=0.8 / 254 + 1e-6)
    with pytest.raises(ValueError, match="size"):
        adapt.unpack(b"XXXX" + data[4:], file)
    for scale in (0.0, -1.0, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="scales"):
            adapt.unpack(data[:4] + struct.pack("<f", scale) + data[8:], file)
    for invalid in (directions[1:], directions * np.nan, np.zeros_like(directions)):
        with pytest.raises(ValueError):
            adapt.encode(invalid)


def test_reject_incomplete_or_degenerate_training(tmp_path):
    (tmp_path / "num_jobs").write_text("1\n")
    identity = np.eye(40, 41)
    one = _record("1", identity)
    flat = b"".join(_record(str(i), identity) for i in range(80))
    for raw in (b"", one, one[:-1], one * 2, one.replace(b"FM", b"DM"), flat):
        (tmp_path / "trans.1").write_bytes(raw)
        with pytest.raises(ValueError):
            adapt.pack(tmp_path)


def test_recipe_switches_both_estimators_only():
    source = """gmm-est-fmllr-gpost --fmllr-update-type=$fmllr_update_type
    --spk2utt=ark:$sdata/JOB/spk2utt $adapt_model "$sifeats"
gmm-latgen-faster $adapt_model $graphdir/HCLG.fst "$pass1feats"
gmm-est-fmllr --fmllr-update-type=$fmllr_update_type
    --spk2utt=ark:$sdata/JOB/spk2utt $adapt_model "$pass1feats"
"""
    recipe = adapt.recipe(source)
    assert "gmm-est-basis-fmllr-gpost " in recipe
    assert "gmm-est-basis-fmllr " in recipe
    assert recipe.count("--size-scale=0.2 --fmllr-min-count=60") == 2
    assert recipe.count('$adapt_model "$graphdir/basis.mat"') == 2
    assert recipe.splitlines()[2] == source.splitlines()[2]
    for invalid in (source[1:], source + source, recipe):
        with pytest.raises(ValueError, match="recipe"):
            adapt.recipe(invalid)


def test_repeat_rescores_raw_states_with_the_same_map_used_for_estimation():
    source = r"""gmm-est-fmllr-gpost --fmllr-update-type=$fmllr_update_type
    --spk2utt=ark:$sdata/JOB/spk2utt $adapt_model "$sifeats"
pass1feats="$sifeats transform-feats ark:$dir/pre_trans.JOB ark:- ark:- |"
gmm-latgen-faster $adapt_model $graphdir/HCLG.fst "$pass1feats"
if [ $stage -le 3 ]; then
  $cmd --max-jobs-run $max_fmllr_jobs JOB=1:$nj $dir/log/fmllr_pass2.JOB.log \
    lattice-determinize-pruned$thread_string --beam=4.0 \
    "ark:gunzip -c $dir/lat.tmp.JOB.gz|" ark:- \| \
    gmm-est-fmllr --fmllr-update-type=$fmllr_update_type \
    --spk2utt=ark:$sdata/JOB/spk2utt $adapt_model "$pass1feats" ark:- ark:$dir/trans_tmp.JOB \
    '&&' compose-transforms --b-is-affine=true ark:$dir/trans_tmp.JOB ark:$dir/pre_trans.JOB \
    ark:$dir/trans.JOB || exit 1;
fi
feats="$sifeats transform-feats ark:$dir/trans.JOB ark:- ark:- |"
gmm-rescore-lattice $final_model "ark:gunzip -c $dir/lat.tmp.JOB.gz|" "$feats" ark:-
"""
    plain = adapt.recipe(source)
    assert plain == adapt.recipe(source, repeat=False)
    assert "fmllr_pass3" not in plain
    extra = adapt.recipe(source, repeat=True)
    assert extra.count("gmm-latgen-faster ") == 1
    assert extra.count("gmm-est-basis-fmllr ") == 2
    assert extra.count("compose-transforms ") == 2
    old, third = extra.split("fmllr_pass3")
    assert "ark:$dir/trans_tmp.mid.JOB || exit 1;" in old
    assert 'pass1feats="$sifeats transform-feats ark:$dir/trans_tmp.mid.JOB' in old
    assert (
        'gmm-rescore-lattice $adapt_model "ark:gunzip -c $dir/lat.tmp.JOB.gz|" '
        '"$pass1feats" ark:- \\| lattice-determinize-pruned' in third
    )
    assert "ark:$dir/trans_tmp.JOB ark:$dir/trans_tmp.mid.JOB" in third
    assert "ark:$dir/trans.JOB || exit 1;" in third
    assert extra.split("\nfi\n")[1] == plain.split("\nfi\n")[1]
    for key in ("fmllr_pass2", "pass1feats=", "lat.tmp.JOB.gz", "lattice-determinize-pruned"):
        with pytest.raises(ValueError):
            adapt.recipe(source.replace(key, "unexpected", 1), repeat=True)
