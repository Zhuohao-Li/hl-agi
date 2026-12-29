"""Synthetic frame tracks and lattice archives, with no Kaldi installation."""

import gzip
import subprocess

import numpy as np
import pytest

from experiments.asr import kaldi_tone as tone


@pytest.mark.parametrize(
    "label,levels,voicing",
    [
        (1, [0.12, 0.1, 0.1], -0.8),
        (2, [-0.2, -0.18, -0.08], -0.65),
        (3, [-0.16, -0.3, -0.25], -0.5),
        (4, [0.12, -0.04, -0.1], -0.6),
    ],
)
def test_recorded_final_contour(label, levels, voicing):
    frames = np.column_stack((np.full(12, voicing), np.repeat(levels, 4)))
    costs = tone._costs(frames)
    assert costs.argmin() + 1 == label
    assert costs.sum() == pytest.approx(0)


@pytest.fixture
def recipe(tmp_path):
    # Two paths share a consonant and differ in the tone of their final.
    # A slightly worse acoustic cost can be offset by a matching pitch curve.
    (tmp_path / "path.sh").write_text(
        """
select-feats() {
    [[ "$1" == 13-14 && "$2" == scp:data/dev/feats.scp ]] || return 1
    cat > "${3#ark,t:}" <<'EOF'
user-a [
0 0
-0.8 0.1
-0.8 0.1
-0.8 0.1 ]
user-b [
0 0
-0.6 0.1
-0.6 -0.05
-0.6 -0.1 ]
EOF
}
lattice-to-nbest() {
    [[ "$1" == --acoustic-scale=0.055555556 && "$2" == --n=50 ]] || return 1
    cat
}
nbest-to-linear() {
    while read -r key id ph len cost; do
        echo "$key $id" >> "${3#ark,t:}"
        echo "$key 0" >> "${4#ark,t:}"
        echo "$key $cost" >> "${5#ark,t:}"
        echo "$key 1 1 ; $ph $len"
    done
}
ali-to-phones() { cat > "${4#ark,t:}"; }
"""
    )
    model = tmp_path / "exp/sat"
    (model / "graph_direct").mkdir(parents=True)
    (model / "graph_direct/words.txt").write_text("妈 1\n骂 2\n", encoding="utf-8")
    (model / "phones.txt").write_text("m 1\na1 2\na4 3\n")
    archive = model / "decode_direct_dev"
    archive.mkdir()
    (archive / "num_jobs").write_text("2")
    for n, key in enumerate(("user-a", "user-b", "stale"), 1):
        data = f"{key}-1 1 2 3 0\n{key}-2 2 3 3 4\n"
        (archive / f"lat.{n}.gz").write_bytes(gzip.compress(data.encode()))
    return tmp_path, archive


def test_tone_reranking_skips_stale_shards_and_needs_no_references(recipe):
    root, _ = recipe
    assert tone.predict(root, "dev") == {"user-a": ["妈"], "user-b": ["骂"]}


def test_invalid_frame_counts(recipe):
    root, archive = recipe
    (archive / "lat.2.gz").write_bytes(gzip.compress(b"user-b-1 1 2 2 0\n"))
    with pytest.raises(ValueError, match="length"):
        tone.predict(root, "dev")


def test_bad_input_is_not_partially_scored(recipe):
    root, archive = recipe
    with pytest.raises(ValueError, match="split"):
        tone.predict(root, "../other")
    (archive / "lat.2.gz").write_bytes(b"broken")
    with pytest.raises(subprocess.CalledProcessError):
        tone.predict(root, "dev")
