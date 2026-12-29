from hashlib import sha256
from io import BytesIO
from pathlib import Path

import pytest

from experiments.asr import kaldi_vox as vox


def test_model_checksum_and_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(vox, "FILES", {"final.mdl": sha256(b"verified").hexdigest()})
    monkeypatch.setattr(vox, "urlopen", lambda *_a, **_kw: BytesIO(b"bad"))
    with pytest.raises(ValueError, match="SHA-256"):
        vox.prepare(tmp_path)
    assert not list(tmp_path.iterdir())
    monkeypatch.setattr(vox, "urlopen", lambda *_a, **_kw: BytesIO(b"verified"))
    vox.prepare(tmp_path)
    monkeypatch.setattr(vox, "urlopen", lambda *_a, **_kw: pytest.fail("expected cache hit"))
    vox.prepare(tmp_path)
    assert (tmp_path / "final.mdl").read_bytes() == b"verified"


@pytest.mark.parametrize(("speakers", "jobs"), [(1, 1), (2, 2)])
def test_lattice_shards_without_reference_data(tmp_path, monkeypatch, speakers, jobs):
    root = tmp_path / "en"
    data = root / "data" / "dev"
    data.mkdir(parents=True)
    features = [f"u{i} a.ark:{i}" for i in range(5)]
    (data / "feats.scp").write_text("\n".join(features) + "\n")
    (data / "utt2spk").write_text("".join(f"u{i} s{i % speakers}\n" for i in range(5)))
    cache = tmp_path / "voxforge"
    cache.mkdir()
    (cache / "words.txt").write_text("TOKEN 1\n")
    monkeypatch.setattr(vox, "prepare", lambda _: None)

    def fake_run(args, *, cwd, stderr, check):
        assert cwd == root and check and args[-2] == cache
        assert "compute-cmvn-stats" in args[2] and "--utt2spk" not in args[2]
        assert "gmm-latgen-faster" in args[2]
        job = args[-1]
        Path(f"{job}.gz").write_bytes(Path(f"{job}.scp").read_bytes())

    monkeypatch.setattr(vox.subprocess, "run", fake_run)
    out = vox.decode(root, "dev", nj=6)
    assert out == root / "exp/vox/decode_vox_dev"
    assert (out.parent / "graph_vox/words.txt").read_text() == "TOKEN 1\n"
    assert int((out / "num_jobs").read_text()) == jobs
    for j in range(jobs):
        assert (out / f"lat.{j + 1}.gz").read_text().splitlines() == features[j::jobs]


def test_reject_bad_request(tmp_path):
    for split, jobs in (("../train", 1), ("dev", 0)):
        with pytest.raises(ValueError):
            vox.decode(tmp_path, split, nj=jobs)
