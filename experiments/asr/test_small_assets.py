"""The package ID covers deployment seeds. Verify expanded files separately."""

import subprocess
import sys

import pytest

from experiments.asr import small_assets, small_bundle, small_run


def seal(work, key="original"):
    flags = [key, "en", "zh"]
    fingerprint, _ = small_assets.inspect(work, flags)
    marker = work / ".ready"
    marker.write_text(" ".join([*flags, fingerprint]) + "\n")
    return marker


def test_missing_execution_permission_cannot_select_host_command(tmp_path):
    script = tmp_path / "recipes/egs/wsj/s5/utils/run.pl"
    script.parent.mkdir(parents=True)
    script.write_text("#!/usr/bin/env perl\n")
    script.chmod(0o755)
    (tmp_path / "recipes/COPYING").write_text("license text")
    seal(tmp_path)
    small_assets.verify(tmp_path, "original")
    script.chmod(0o644)
    with pytest.raises(ValueError, match="not executable.*run.pl"):
        small_assets.verify(tmp_path, "original")


def test_verify_cache_from_isolated_zipapp(tmp_path):
    app, work = tmp_path / "app.pyz", tmp_path / "ready"
    assets = tmp_path / "assets"
    assets.mkdir()
    small_bundle._write(app, assets)
    graph = work / "kaldi/exp/sat/graph_direct/HCLG.fst"
    graph.parent.mkdir(parents=True)
    graph.write_bytes(b"fst")
    (graph.parent / "duplicate").hardlink_to(graph)
    link = work / "kaldi/other"
    link.symlink_to(graph.parent)
    marker = seal(work, small_run._key(app))
    expected = 3 + marker.stat().st_size
    command = [sys.executable, "-I", app, "verify", work]
    result = subprocess.check_output(command, cwd=tmp_path, text=True)
    assert "search 3\n" in result
    assert result.endswith(f"cache_bytes {expected}\n")
    graph.write_bytes(b"alt")
    result = subprocess.run(command, check=False, cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode and "have changed" in result.stderr


@pytest.mark.parametrize("change", ["add", "drop", "replace", "labels", "marker", "key", "link"])
def test_cache_must_match_artifacts_and_package(tmp_path, change):
    data = tmp_path / "kaldi/lang_fourgram"
    data.mkdir(parents=True)
    (data / "G.carpa").write_bytes(b"old")
    (data / "calibrate").touch()
    marker = seal(tmp_path)
    key = "original"
    small_assets.verify(tmp_path, key)
    if change == "add":
        (data / "topic.bin").touch()
    elif change == "drop":
        (data / "calibrate").unlink()
    elif change == "replace":
        (data / "G.carpa").write_bytes(b"new")
    elif change == "labels":
        marker.write_text(marker.read_text().replace("en zh", "zh"))
    elif change == "marker":
        marker.write_text("original en zh")
    elif change == "key":
        key = "different"
    else:
        (data / "link").symlink_to(tmp_path.parent)
    with pytest.raises(ValueError):
        small_assets.verify(tmp_path, key)
