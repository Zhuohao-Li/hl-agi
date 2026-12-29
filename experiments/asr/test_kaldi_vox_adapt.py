from pathlib import Path

import pytest

from experiments.asr import kaldi_vox_adapt as adapt


@pytest.fixture
def initial(tmp_path, monkeypatch):
    """Interleaved shards from one speaker; no reference transcript exists."""
    root = tmp_path / "en"
    data = root / "data/dev"
    data.mkdir(parents=True)
    (data / "feats.scp").write_text("a f:0\nb f:1\nc f:2\n")
    (data / "utt2spk").write_text("a p\nb p\nc p\n")
    (data / "spk2utt").write_text("p a b c\n")
    source = root / "exp/vox/decode_vox_dev"
    source.mkdir(parents=True)
    (source / "num_jobs").write_text("2\n")
    (source / "lat.1.gz").write_text("a f:0\nc f:2\n")
    (source / "lat.2.gz").write_text("b f:1\n")
    cache = tmp_path / "voxforge"
    cache.mkdir()
    (cache / "words.txt").write_text("TOKEN 1\n")
    monkeypatch.setattr(adapt, "prepare", lambda _: None)

    def fake_run(args, *, cwd, stderr, check):
        assert cwd == root and check and args[4] == cache
        if args[3] == "adapt":
            _, _, script, _, _, split, work, *shards = args
            assert split == data and len(shards) == 2
            assert "--spk2utt" in script and "--utt2spk" in script
            assert "scp:$tmp/post.scp" in script
            (work / "post.scp").write_text("".join(path.read_text() for path in shards))
            (work / "adapt.scp").write_bytes((split / "feats.scp").read_bytes())
        else:
            assert "gmm-latgen-faster" in args[2]
            job = args[-1]
            Path(f"{job}.gz").write_bytes(Path(f"{job}.scp").read_bytes())

    monkeypatch.setattr(adapt.subprocess, "run", fake_run)
    return root, source


def test_merge_all_posteriors_before_repartitioning(initial):
    root, source = initial
    out = adapt.decode(root, "dev", nj=5)
    assert out == source.parent / "decode_adapt_dev"
    assert (out / "num_jobs").read_text() == "3\n"
    assert (out.parent / "graph_adapt/words.txt").read_text() == "TOKEN 1\n"
    rows = "".join((out / f"lat.{i}.gz").read_text() for i in (1, 2, 3))
    assert rows == (root / "data/dev/feats.scp").read_text()
    assert (source / "lat.1.gz").read_text() == "a f:0\nc f:2\n"


@pytest.mark.parametrize("second", ["", "c f:2\n", "x f:8\n"])
def test_incomplete_posteriors_stop_before_decoding(initial, second):
    root, source = initial
    (source / "lat.2.gz").write_text(second)
    with pytest.raises(ValueError, match="posteriors"):
        adapt.decode(root, "dev")
    assert not (source.parent / "decode_adapt_dev/num_jobs").exists()


def test_reject_bad_request(tmp_path):
    for split, jobs in (("../dev", 1), ("dev", 0)):
        with pytest.raises(ValueError):
            adapt.decode(tmp_path, split, nj=jobs)
