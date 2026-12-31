import subprocess
from pathlib import Path

import pytest

from experiments.asr import kaldi_setup


@pytest.mark.parametrize("inference", [True, False])
def test_configure_scoped_to_language(tmp_path, inference):
    root = tmp_path / "my folder"
    tools = tmp_path / "bin"
    tools.mkdir()
    command = "gmm-latgen-faster" if inference else "gmm-init-mono"
    for binary in (command, "fstcompile", "gmm-est-fmllr"):
        exe = tools / binary
        exe.touch()
        exe.chmod(0o755)
    src = tmp_path / "recipes"
    for directory in ("wsj/s5/steps", "wsj/s5/utils", "aishell/s5/conf"):
        (src / "egs" / directory).mkdir(parents=True)
    for name in ("mfcc", "pitch"):
        (src / "egs/aishell/s5/conf" / f"{name}.conf").write_text(name)
    with pytest.raises(FileNotFoundError, match="Missing executable"):
        kaldi_setup.configure(root, "zh", src, tools, inference=not inference)
    kaldi_setup.configure(root, "zh", src, tools, inference=inference)
    kaldi_setup.configure(root, "zh", src, tools, inference=inference)
    assert (root / "conf/pitch.conf").read_text() == "pitch"
    assert (root / "steps").resolve() == src / "egs/wsj/s5/steps"
    out = subprocess.check_output(
        ["bash", "-c", "source ./path.sh && command -v fstcompile"], cwd=root, text=True
    )
    assert Path(out.strip()) == tools / "fstcompile"


def test_wrong_archive_is_never_extracted(tmp_path):
    (tmp_path / "recipe.tar.gz").write_bytes(b"wrong")
    with pytest.raises(ValueError, match="Unexpected"):
        kaldi_setup.unpack(tmp_path)
    assert not (tmp_path / "source").exists()
