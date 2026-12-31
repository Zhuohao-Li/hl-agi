"""File accounting tests with tiny synthetic archives and decoder caches."""

from zipfile import ZIP_DEFLATED, ZipFile

import pytest

from experiments.asr import small_assets, small_profile, small_run


def _release(root, bilingual=True):
    app, work = root / "app.pyz", root / "work"
    with ZipFile(app, "w") as z:
        z.writestr("__main__.py", b"source", ZIP_DEFLATED)
        z.writestr("acoustic/en.sat", b"english")
        z.writestr("zh_lm/suffix.kn", b"lm")
        z.writestr("acoustic/tree.basis", b"basis")
        if bilingual:
            z.writestr("native/bin/tool.xz", b"binary")
    words = work / "kaldi" / small_run.ROOTS["en"] / "words.txt"
    words.parent.mkdir(parents=True)
    words.write_bytes(b"abc")
    words.with_name("alias").symlink_to(words.name)
    flags = [small_run._key(app), "en"]
    if bilingual:
        model = work / "asr/kaldi_charlm/G.carpa"
        model.parent.mkdir(parents=True)
        model.write_bytes(b"model")
        for name in ("zh", "tree"):
            old = work / "kaldi" / small_run.ROOTS[name] / "G.fst"
            old.parent.mkdir(parents=True)
            old.hardlink_to(model)
        (work / "native").mkdir()
        (work / "native/tool").write_bytes(b"binary")
        flags.extend(("zh", "native"))
    digest, _ = small_assets.inspect(work, flags)
    (work / ".ready").write_text(" ".join([*flags, digest]))
    return app, work


@pytest.mark.parametrize("bilingual", [True, False])
def test_account_for_shared_and_language_files(tmp_path, bilingual):
    app, work = _release(tmp_path, bilingual)
    stats = small_profile.profile(app, work)
    dist, cache = stats["distribution"], stats["cache"]
    assert dist["by_kind"] == small_run.sizes(app)
    assert dist["bytes"] == app.stat().st_size == sum(dist["by_language"].values())
    assert dist["by_language"]["en"] == dist["by_language"]["zh"] == 7
    assert dist["speech_tools"] == ("bundled" if bilingual else "external")
    assert cache["bytes"] == sum(cache["by_kind"].values()) == sum(cache["by_language"].values())
    assert cache["by_language"]["en"] == 3
    assert cache["by_language"].get("zh", 0) == (5 if bilingual else 0)
    assert cache["symlinks"] == 1
    assert cache["hardlink_savings"] == (10 if bilingual else 0)
    assert cache["bytes_if_copied"] == cache["bytes"] + cache["hardlink_savings"]
    assert cache["bytes_if_copied"] == sum(cache["by_language_if_copied"].values())
    assert stats["package_plus_cache_bytes"] == dist["bytes"] + cache["bytes"]


@pytest.mark.parametrize("case", ["outside", "nested", "marker", "hardlink", "extra"])
def test_inventory_rejects_external_and_untracked_entries_before_hashing(
    tmp_path, case, monkeypatch
):
    app, work = _release(tmp_path)
    outside = tmp_path / "outside"
    outside.write_bytes(b"external")
    bad = work / "native/bad"
    if case == "outside":
        bad.symlink_to(outside)
    elif case == "nested":
        bad.symlink_to(tmp_path)
        (work / "native/other").symlink_to(bad / "outside")
    elif case == "marker":
        (work / ".ready").unlink()
        (work / ".ready").symlink_to(outside)
    elif case == "hardlink":
        bad.hardlink_to(outside)
    else:
        (work / "extra").write_bytes(b"unverified")
    monkeypatch.setattr(small_assets, "verify", lambda *_: pytest.fail("premature file read"))
    with pytest.raises(ValueError, match="[Ll]ink|extra"):
        small_profile.profile(app, work)


def test_profile_verifies_cache_and_package(tmp_path):
    app, work = _release(tmp_path)
    (work / "native/tool").write_bytes(b"edited")
    with pytest.raises(ValueError, match="changed"):
        small_profile.profile(app, work)
    with ZipFile(app, "a") as archive:
        archive.writestr("other", b"revision")
    with pytest.raises(ValueError, match="Wrong package"):
        small_profile.profile(app, work)


def test_single_mandarin_cache_needs_its_marker(tmp_path):
    app, work = _release(tmp_path, bilingual=False)
    with ZipFile(app, "a") as archive:
        archive.writestr("zh_graph/single", b"1")
    words = work / "kaldi" / small_run.ROOTS["en"] / "words.txt"
    model = work / "kaldi" / small_run.ROOTS["zh"]
    model.parent.mkdir()
    words.parent.rename(model)
    flags = [small_run._key(app), "zh"]

    def seal():
        digest, _ = small_assets.inspect(work, flags)
        (work / ".ready").write_text(" ".join([*flags, digest]))

    seal()
    with pytest.raises(ValueError, match="languages"):
        small_profile.profile(app, work)
    flags.append("single-zh")
    seal()
    stats = small_profile.profile(app, work)
    assert set(stats["cache"]["by_language"]) == {"zh", "shared"}
    assert stats["distribution"]["by_language"]["zh"] == 8
