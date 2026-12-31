"""Check the offline, inference-only command list without requiring an Apple compiler."""

import hashlib
import io
import tarfile

import pytest

from experiments.asr import small_native as native
from experiments.asr import small_native_build as build


def test_native_dispatcher_names_every_kaldi_command_once(tmp_path):
    main = build._driver(tmp_path).read_text()
    commands = {name for group in native.KALDI.values() for name in group.split()}
    assert commands.isdisjoint(native.FST)
    assert commands | set(native.FST) == set(native.COMMANDS)
    assert not {"nnet", "nnet2", "nnet3", "chain", "rnnlm"} & (native.KALDI | build.LIBS).keys()
    for name in commands:
        symbol = "cmd_" + name.replace("-", "_")
        assert main.count(f'if (name == "{name}") return {symbol}(argc, argv);') == 1
        assert (tmp_path / f"{name}.h").read_text() == f'int main(int, char **) asm("_{symbol}");\n'
    adapter = build.Path(build.__file__).with_name("native_fst.cc").read_text()
    for name in native.FST:
        assert adapter.count(f'name == "{name}"') == 1


def test_native_sources_are_pinned_scoped_and_complete(tmp_path, monkeypatch):
    archive = tmp_path / "recipe.tar.gz"
    prefix = f"kaldi-{build.COMMIT}"
    with tarfile.open(archive, "w:gz") as file:
        for name in ["COPYING", "src/bin/test.cc", "src/lib/x.h", "src/nnet/train.cc"]:
            member = tarfile.TarInfo(prefix + "/" + name)
            member.size = 1
            file.addfile(member, io.BytesIO(b"a"))
    dest = tmp_path / "stage"
    with pytest.raises(ValueError, match="Unexpected local Kaldi"):
        build._sources(tmp_path, dest)
    assert not dest.exists()
    monkeypatch.setattr(build, "SHA256", hashlib.sha256(archive.read_bytes()).hexdigest())
    monkeypatch.setattr(build, "KALDI", {"bin": "test"})
    monkeypatch.setattr(build, "LIBS", {})
    src, units = build._sources(tmp_path, dest)
    assert units == ["bin/test.cc"]
    assert (src / "lib/x.h").read_bytes() == (src.parent / "COPYING").read_bytes() == b"a"
    assert not (src / "nnet/train.cc").exists()
    monkeypatch.setattr(build, "LIBS", {"lib": "absent"})
    with pytest.raises(ValueError, match="Missing Kaldi sources"):
        build._sources(tmp_path, tmp_path / "incomplete")


def test_native_build_leaves_no_partial_installation(tmp_path, monkeypatch):
    monkeypatch.setattr(build.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(build.platform, "machine", lambda: "arm64")
    base = tmp_path / "base"
    target = tmp_path / "tools"
    base.mkdir()
    with pytest.raises(FileExistsError):
        build.build(base, base)
    with pytest.raises(ValueError, match="outside"):
        build.build(base, base / "inside")

    def fail(source, work, stage):
        stage.mkdir()
        (stage / "partial").touch()
        raise RuntimeError("link failed")

    monkeypatch.setattr(build, "_engine", fail)
    with pytest.raises(RuntimeError, match="link failed"):
        build.build(base, target)
    assert list(tmp_path.iterdir()) == [base]
