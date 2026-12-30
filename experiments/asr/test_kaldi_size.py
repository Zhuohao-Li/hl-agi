import pytest

from experiments.asr import kaldi_size


def test_count_only_inference_artifacts(tmp_path):
    sat = tmp_path / "zh/exp/sat"
    sat.mkdir(parents=True)
    (sat / "temp.log").write_bytes(bytes(100))
    for name in kaldi_size.SAT_FILES:
        (sat / name).write_bytes(b"x")
    for name in ("direct", "lm3", "words"):
        graph = sat / f"graph_{name}"
        graph.mkdir()
        for item in ("HCLG.fst", "words.txt", "phones.txt"):
            (graph / item).write_bytes(b"x")
    for lm in ("lm3", "dense"):
        d = tmp_path / f"zh/data/lang_{lm}"
        d.mkdir(parents=True)
        for item in ("G.fst", "words.txt"):
            (d / item).write_bytes(b"ab")
    assert kaldi_size.payload(tmp_path, "zh") == {"acoustic": 6, "graphs": 9, "lm": 8, "vox": 0}
    (sat / "graph_direct/HCLG.fst").unlink()
    with pytest.raises(FileNotFoundError):
        kaldi_size.payload(tmp_path, "zh")


@pytest.mark.parametrize("lang", ["zh", "en"])
def test_scaled_payload_excludes_unused_graphs_and_training_data(tmp_path, lang):
    root = tmp_path / "scale" / lang
    sat = root / "exp/sat"
    direct = sat / "graph_direct"
    direct.mkdir(parents=True)
    for name in kaldi_size.SAT_FILES:
        (sat / name).write_bytes(b"x")
    for name in ("HCLG.fst", "words.txt", "phones.txt"):
        (direct / name).write_bytes(b"x")
    (sat / "ali.1.gz").write_bytes(bytes(4096))
    if lang == "en":
        for name, graph in (("full", "G.carpa"), ("books", "G.fst")):
            folder = root / f"data/lang_{name}"
            folder.mkdir(parents=True)
            (folder / graph).write_bytes(b"xx")
            (folder / "words.txt").write_bytes(b"x")
        vox = root.parent / "voxforge"
        vox.mkdir()
        for name in kaldi_size.FILES:
            (vox / name).write_bytes(b"x")
    assert kaldi_size.payload(tmp_path, lang, scaled=True) == {
        "acoustic": 6,
        "graphs": 3,
        "lm": 6 if lang == "en" else 0,
        "vox": 4 if lang == "en" else 0,
    }
