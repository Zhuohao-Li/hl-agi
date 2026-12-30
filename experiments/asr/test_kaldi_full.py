"""Exercise the streaming filter and exact LM replacement on tiny synthetic files."""

import gzip
import math
import shutil
import subprocess
from hashlib import file_digest
from pathlib import Path

import pytest

from experiments.asr import kaldi_full

WORDS = "<eps> 0\n<unk> 1\ncat 2\n#0 3\n<s> 4\n</s> 5\n"
ARPA = r"""\data\
ngram 1=5
ngram 2=5
ngram 3=2
ngram 4=2

\1-grams:
-1 <s>
-1 </s>
-2 <UNK>
-2 CAT -0.5
-2 DOG
\2-grams:
-1 <s> CAT
-1 CAT CAT
-1 CAT </s>
-1 CAT DOG
-1 <s> </s>
\3-grams:
-1 <s> CAT CAT -0.2
-1 CAT CAT </s>
\4-grams:
-0.3 <s> CAT CAT </s>
-1 <s> CAT CAT DOG
\end\
"""


@pytest.fixture
def recipe(tmp_path):
    for name in ("data/lang", "data/lang_books", "exp/sat/graph_direct"):
        folder = tmp_path / name
        folder.mkdir(parents=True)
        (folder / "words.txt").write_text(WORDS)
    (tmp_path / "path.sh").write_text(
        """
arpa-to-const-arpa() {
  test "$1 $2 $3" = '--bos-symbol=4 --eos-symbol=5 --unk-symbol=1'
  cp "$4" "$5"
}
fstproject() {
  test "$1" = '--project_type=output'
  cp "$2" "$3"
}
lattice-lmrescore() {
  test "$1" = '--lm-scale=-1.0' && test "$(cat "$3")" = old || return 1
  sed 's/old/removed/'
}
lattice-compose() {
  test "$1 $3" = 'ark:- ark:-' && test "$(cat "$2")" = aliases || return 1
  sed 's/removed/alias removed/'
}
lattice-lmrescore-const-arpa() {
  test "$1" = '--lm-scale=1.0' && test "$(cat "$3")" = full || return 1
  sed 's/removed/full/'
}
"""
    )
    return tmp_path


@pytest.mark.skipif(not shutil.which("c++"), reason="needs a C++17 compiler")
@pytest.mark.parametrize("order", [3, 4])
def test_stream_maps_words_and_preserves_lower_order_backoffs(recipe, monkeypatch, order):
    source = ARPA
    if order == 3:
        source = source.replace("ngram 4=2\n", "").split(r"\4-grams:")[0] + "\\end\\\n"
    archive = recipe / f"{order}-gram.arpa.gz"
    archive.write_bytes(gzip.compress(source.encode()))
    with archive.open("rb") as stream:
        monkeypatch.setitem(
            kaldi_full.CHECKSUMS, archive.name, file_digest(stream, "md5").hexdigest()
        )
    target = kaldi_full.build(recipe, archive)
    assert target == recipe / ("data/lang_fourgram" if order == 4 else "data/lang_full")
    text = (target / "G.carpa").read_text()
    assert (target / "words.txt").read_text() == WORDS
    assert "ngram 1=4" in text and "ngram 2=3" in text and "ngram 3=2" in text
    assert "-2\t2\t-0.5" in text
    assert ("-1\t4 2 2\t-0.2" in text) == (order == 4)
    assert ("-0.3\t4 2 2 5" in text) == (order == 4)
    assert "DOG" not in text


def test_reject_invalid_local_archive(recipe):
    archive = recipe / "4-gram.arpa.gz"
    archive.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        kaldi_full.build(recipe, archive)
    with pytest.raises(ValueError, match="4-gram"):
        kaldi_full.build(recipe, recipe / "3-gram.arpa.gz", fourgram=True)


def test_native_fourgram_changes_the_final_transition(recipe, monkeypatch):
    tools = Path(__file__).resolve().parents[2] / ".cache/kaldi/env/bin"
    decoder = tools / "lattice-lmrescore-const-arpa"
    if not (decoder.is_file() and shutil.which("c++")):
        pytest.skip("Native check needs the local Kaldi installation and a C++17 compiler")
    archive = recipe / "4-gram.arpa.gz"
    archive.write_bytes(gzip.compress(ARPA.encode()))
    with archive.open("rb") as stream:
        monkeypatch.setitem(
            kaldi_full.CHECKSUMS, archive.name, file_digest(stream, "md5").hexdigest()
        )
    monkeypatch.setattr(kaldi_full, "FOURGRAM", archive)
    (recipe / "path.sh").write_text(f'export PATH="{tools}:$PATH"\n')
    model = kaldi_full.build(recipe, fourgram=True) / "G.carpa"
    result = subprocess.run(
        [decoder, "ark:-", model, "ark,t:-"],
        input="catcat \n0 1 2 0,0,1\n1 2 2 0,0,2\n2 0,0,\n\n",
        check=True,
        text=True,
        stdout=subprocess.PIPE,
    )
    # The model ends <s> CAT CAT with log10 P(</s>)=-0.3. Its trigram
    # fallback would give a different cost, so a dropped order fails here.
    final = result.stdout.strip().splitlines()[-1].split()[-1]
    assert float(final.split(",")[0]) == pytest.approx(0.3 * math.log(10), abs=1e-5)


def test_rescore_from_direct_without_references(recipe):
    lm = recipe / "data/lang_full"
    lm.mkdir()
    (lm / "words.txt").write_text(WORDS)
    (lm / "G.carpa").write_text("full")
    (recipe / "data/lang_books/G.fst").write_text("old")
    src = recipe / "exp/sat/decode_direct_dev"
    src.mkdir()
    (src / "num_jobs").write_text("2")
    for i in (1, 2):
        (src / f"lat.{i}.gz").write_bytes(gzip.compress(f"utt{i} old\n".encode()))
    target = kaldi_full.rescore(recipe, "dev")
    assert target == recipe / "exp/sat/decode_full_dev"
    assert (target / "num_jobs").read_text().strip() == "2"
    for i in (1, 2):
        assert gzip.decompress((target / f"lat.{i}.gz").read_bytes()) == f"utt{i} full\n".encode()
    shutil.copytree(lm, recipe / "data/lang_fourgram")
    kaldi_full.main(["--root", str(recipe), "--split", "dev", "--fourgram"])
    assert (recipe / "exp/sat/decode_fourgram_dev/lat.2.gz").exists()
    assert (target / "lat.2.gz").exists()
    (recipe / "data/lang_fourgram/aliases.fst").write_text("aliases")
    for si in (False, True):
        if si:
            shutil.copytree(src, src.with_suffix(".si"))
        scored = kaldi_full.rescore(recipe, "dev", fourgram=True, first_pass=si)
        assert gzip.decompress((scored / "lat.2.gz").read_bytes()) == b"utt2 alias full\n"
    (lm / "words.txt").write_text("changed 1\n")
    with pytest.raises(ValueError, match="word IDs"):
        kaldi_full.rescore(recipe, "dev")
    with pytest.raises(ValueError, match="simple"):
        kaldi_full.rescore(recipe, "../dev")


def test_identity_transform_uses_only_first_pass_when_needed(recipe, monkeypatch):
    active = {"a": True, "b": False}
    monkeypatch.setattr(kaldi_full.kaldi_gate, "by_utterance", lambda *_: active)
    calls = []
    temperatures = []

    def rescore(root, split, *, fourgram, first_pass):
        assert split == "demo" and fourgram
        calls.append(first_pass)

    def decode(self, sources, penalty):
        (source,) = sources
        assert source.first_pass == calls[-1] and source.lmwt == 15
        assert penalty == (-0.25 if source.temperature == 1.5 else 0)
        temperatures.append(source.temperature)
        return {k: ["first" if source.first_pass else "adapted"] for k in active}

    monkeypatch.setattr(kaldi_full, "rescore", rescore)
    monkeypatch.setattr(kaldi_full.kaldi_fusion._Session, "blend", decode)
    assert kaldi_full.gated(recipe, "demo") == {"a": ["adapted"], "b": ["first"]}
    assert calls == [True, False]
    assert temperatures == [1, 1]
    (recipe / "exp/sat/graph_direct/basis.mat").touch()
    kaldi_full.gated(recipe, "demo")
    assert temperatures[2:] == [1.5, 1.5]
    active["a"] = False
    calls.clear()
    assert kaldi_full.gated(recipe, "demo") == {"a": ["first"], "b": ["first"]}
    assert calls == [True]
    monkeypatch.setattr(kaldi_full.kaldi_fusion._Session, "blend", lambda *_, **kwargs: {})
    with pytest.raises(ValueError, match="utterance map"):
        kaldi_full.gated(recipe, "demo")


@pytest.mark.parametrize("mode", ["single", "fast"])
def test_calibrated_paths_preserve_identity_fallback(recipe, monkeypatch, mode):
    from experiments.asr import kaldi_calibration

    active = {"a": True, "b": False}
    monkeypatch.setattr(kaldi_full.kaldi_gate, "by_utterance", lambda *_: active)
    monkeypatch.setattr(kaldi_full, "rescore", lambda *args, **kwargs: None)
    marker = recipe / "data/lang_fourgram/calibrate"
    marker.parent.mkdir(exist_ok=True)
    marker.write_text(mode)
    with pytest.raises(ValueError, match="calibration"):
        kaldi_full.gated(recipe, "demo")
    (recipe / "exp/sat/graph_direct/basis.mat").touch()

    def decode(self, sources, penalty):
        assert next(iter(sources)).first_pass
        return {"a": ["unused"], "b": ["first"]}

    def calibrate(root, split, baseline, *, fast):
        assert root == recipe and split == "demo"
        assert baseline == {"a": [], "b": ["first"]}
        assert fast == (mode == "fast")
        return {**baseline, "a": ["calibrated"]}

    monkeypatch.setattr(kaldi_full.kaldi_fusion._Session, "blend", decode)
    monkeypatch.setattr(kaldi_calibration, "rerank", calibrate)
    assert kaldi_full.gated(recipe, "demo") == {"a": ["calibrated"], "b": ["first"]}
