import wave

import pytest

from experiments.asr import kaldi_expand as grow


@pytest.mark.parametrize(("lang", "forbidden"), [("zh", "S0723"), ("en", "460")])
def test_prevent_held_speaker_and_repeat_id(tmp_path, lang, forbidden):
    train = (tmp_path / "x.wav", "a", "speaker", "a1")
    for extra in [(train[0], "a", forbidden, "b"), train]:
        with pytest.raises(ValueError, match="duplicate"):
            grow.select(lang, [train], [extra], {"a"})


def test_filter_only_unpronounceable_additions(tmp_path):
    rows = [
        (tmp_path / "train.wav", word, "1", str(i))
        for i, word in enumerate(["hi", "it's", "unseen"])
    ]
    selected, dropped = grow.select("en", rows[:1], rows[1:], {"hi", "it's"})
    assert selected == rows[:2] and dropped == 1
    with pytest.raises(ValueError, match="Seed recording"):
        grow.select("en", rows[:1], rows[1:], {"it's"})
    with pytest.raises(ValueError, match="No usable"):
        grow.select("en", rows[:1], rows[1:], {"hi"})


def test_guard_against_reusing_a_changed_manifest(tmp_path, monkeypatch):
    from experiments.asr import libri_more

    root = tmp_path / "scale/en"
    (root / "data/lang").mkdir(parents=True)
    (root / "data/lang/words.txt").write_text("a 1\nb 2\n")
    path = tmp_path / "demo.wav"
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, 16000, 0, "NONE", ""))
        stream.writeframes(bytes(200))
    monkeypatch.setattr(grow.kaldi_refresh, "workspace", lambda *args: root)
    monkeypatch.setattr(grow.kaldi_data, "_rows", lambda *args: [(path, "a", "a", "1")])
    monkeypatch.setattr(libri_more, "records", lambda: [(path, "b", "b", "2")])
    grow.prepare(tmp_path, "en")
    assert len((root / "data/train/text").read_text().splitlines()) == 2
    monkeypatch.setattr(libri_more, "records", lambda: [(path, "b", "b", "3")])
    with pytest.raises(ValueError, match="different training"):
        grow.prepare(tmp_path, "en")


def test_later_expansion_is_distinct_and_contains_the_first_speech(tmp_path, monkeypatch):
    from experiments.asr import libri_more

    root = tmp_path / "wide/en"
    (root / "data/lang").mkdir(parents=True)
    (root / "data/lang/words.txt").write_text("one 1\ntwo 2\nthree 3\n")
    rows = []
    for word in ("one", "two", "three"):
        path = tmp_path / f"{word}.wav"
        with wave.open(str(path), "wb") as stream:
            stream.setparams((1, 2, 16000, 0, "NONE", ""))
            stream.writeframes(bytes(42 * len(word)))
        rows.append((path, word, "speaker", word))

    def workspace(base, lang, name, *, from_scale):
        assert from_scale and base / name / lang == root
        return root

    monkeypatch.setattr(grow.kaldi_refresh, "workspace", workspace)
    monkeypatch.setattr(grow.kaldi_data, "_rows", lambda *a: rows[:1])
    monkeypatch.setattr(libri_more, "records", lambda: rows[1:2])
    with pytest.raises(ValueError, match="isolated"):
        grow.prepare(tmp_path, "en", more=rows[2:])
    with pytest.raises(ValueError, match="duplicate"):
        grow.prepare(tmp_path, "en", name="wide", more=rows[1:])
    calls = []
    monkeypatch.setattr(grow.kaldi_recipe, "features", lambda *args: calls.append(args))
    monkeypatch.setattr(grow.kaldi_refresh, "align", lambda *args: calls.append(args))
    monkeypatch.setattr(
        grow.kaldi_refresh, "fit", lambda r, gaussians: calls.append((r, gaussians))
    )
    grow.fit(tmp_path, "en", "all", 4, name="wide", more=rows[2:], gaussians=48000)
    assert calls == [(root, "en", "train", 4), (root, 4), (root, 48000)]
    assert {line.split()[1] for line in (root / "data/train/text").read_text().splitlines()} == {
        "one",
        "two",
        "three",
    }
