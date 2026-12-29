import subprocess
from pathlib import Path

import pytest

from experiments.asr import kaldi_recipe as recipe


@pytest.mark.parametrize(("lang", "script"), [("zh", "make_mfcc_pitch"), ("en", "make_mfcc")])
def test_features_limit_jobs_and_detect_dropped_audio(tmp_path, monkeypatch, lang, script):
    folder = tmp_path / "data/dev"
    folder.mkdir(parents=True)
    (folder / "spk2utt").write_text("a a1 a2\n")
    (folder / "wav.scp").write_text("a1 1.wav\na2 2.wav\n")
    (folder / "feats.scp").write_text("a1 feat\n")
    calls = []
    monkeypatch.setattr(recipe, "run", lambda *args: calls.append(args))
    with pytest.raises(ValueError, match="missing features"):
        recipe.features(tmp_path, lang, "dev", 4)
    assert calls[0][1:4] == (f"steps/{script}.sh", "--nj", "1")
    assert calls[1][1] == "steps/compute_cmvn_stats.sh"


def test_reject_incompatible_word_graph(tmp_path, monkeypatch):
    from experiments.asr import kaldi_words

    for name in ("lang", "lang_words"):
        folder = tmp_path / "data" / name
        folder.mkdir(parents=True)
        (folder / "phones.txt").write_text(name)
    monkeypatch.setattr(kaldi_words, "build", lambda root: root / "lm_words.arpa")
    monkeypatch.setattr(recipe, "dictionary", lambda *args: None)
    with pytest.raises(ValueError, match="phone IDs"):
        recipe.grammar(tmp_path, "zh", "words")
    with pytest.raises(ValueError, match="English only"):
        recipe.grammar(tmp_path, "zh", "books")


def test_gmm_only_training_resumes_after_failure(tmp_path):
    script = Path(recipe.__file__).with_name("kaldi_train.sh")
    (tmp_path / "path.sh").touch()
    steps = tmp_path / "steps"
    steps.mkdir()
    for name in [
        "train_mono",
        "align_si",
        "train_deltas",
        "train_lda_mllt",
        "align_fmllr",
        "train_sat",
    ]:
        stub = steps / f"{name}.sh"
        stub.write_text("""#!/bin/bash
set -e
out=${!#}
[[ " $* " == *" data/train data/lang "* ]]
echo "$out" >> calls
mkdir -p "$out"
echo model > "$out/final.mdl"
if [[ "$out" == exp/tri1 && ! -e retry ]]; then touch retry; exit 1; fi
""")
        stub.chmod(0o755)

    def invoke(nj):
        return subprocess.run(
            ["bash", script, str(nj)], cwd=tmp_path, capture_output=True, check=False
        ).returncode

    assert invoke(0) == 2
    assert invoke(2) == 1
    assert invoke(2) == 0
    assert invoke(2) == 0
    assert invoke(3) == 2
    assert (tmp_path / "calls").read_text().splitlines() == [
        "exp/mono",
        "exp/mono_ali",
        "exp/tri1",
        "exp/tri1",
        "exp/tri1_ali",
        "exp/tri2",
        "exp/tri2_ali",
        "exp/sat",
    ]
