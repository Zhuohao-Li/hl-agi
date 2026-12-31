"""Measure a trusted ASR package and its completed, dedicated cache.

Run python -m experiments.asr.small_profile APP.pyz WORK. Allocation means POSIX
st_blocks for regular files only. File systems can share extents across inodes.
"""

import argparse
import json
import stat
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

from . import small_assets, small_run, small_source


def _owner(name):
    for lang, trees in small_run.LANGUAGES.items():
        if name.startswith((f"{lang}_graph/", f"{lang}_lm/")):
            return lang
        for tree in trees:
            if name.startswith((f"acoustic/{tree}.", f"kaldi/{small_run.ROOTS[tree]}/")):
                return lang
    return "zh" if name.startswith("asr/kaldi_charlm/") else "shared"


def _inventory(work):
    """Collect lstat metadata first. Accept only direct links inside the inventory."""
    roots = {"asr", "kaldi", "native", "recipes"}
    pending = [work]
    entries, links = set(), {}
    files = defaultdict(list)
    while pending:
        for path in pending.pop().iterdir():
            info = path.lstat()
            if path.parent == work:
                folder = path.name in roots and stat.S_ISDIR(info.st_mode)
                marker = path.name == ".ready" and stat.S_ISREG(info.st_mode)
                if not (folder or marker):
                    raise ValueError(f"Linked or extra cache entry: {path}")
            if stat.S_ISLNK(info.st_mode):
                links[path] = path.parent / path.readlink()
                continue
            entries.add(path)
            if stat.S_ISDIR(info.st_mode):
                pending.append(path)
            elif stat.S_ISREG(info.st_mode):
                if path.name == ".DS_Store":
                    raise ValueError(f"Unverified extra file: {path}")
                files[info.st_dev, info.st_ino].append((path, info))
            else:
                raise ValueError(f"Unexpected cache entry: {path}")
    for path, target in links.items():
        if target not in entries:
            raise ValueError(f"External, chained or dangling cache link: {path}")
    unique, copied = Counter(), Counter()
    allocated = 0
    for paths in files.values():
        _, info = paths[0]
        if info.st_nlink != len(paths):
            raise ValueError("Cache has a hard link outside the inventory")
        owners = set()
        for path, _ in paths:
            owner = _owner(path.relative_to(work).as_posix())
            owners.add(owner)
            copied[owner] += info.st_size
        unique[owners.pop() if len(owners) == 1 else "shared"] += info.st_size
        allocated += info.st_blocks * 512
    return unique, copied, allocated, len(links)


def profile(app, work):
    if not stat.S_ISREG(app.lstat().st_mode) or not stat.S_ISDIR(work.lstat().st_mode):
        raise ValueError("Expected a regular app and a direct cache directory")
    work = work.resolve(strict=True)
    distribution = small_run.sizes(app)
    by_language = Counter(shared=distribution["container"])
    with ZipFile(app) as archive:
        names = set(archive.namelist())
        if len(names) != len(archive.infolist()):
            raise ValueError("Duplicate package members")
        temporary_zip = len(small_source.read(archive)[0]) if small_source.BLOCK in names else 0
        for entry in archive.infolist():
            by_language[_owner(entry.filename)] += entry.compress_size
    if by_language.total() != distribution.total() or distribution["container"] < 0:
        raise ValueError("Inconsistent package byte counts")
    unique, copied, allocated, links = _inventory(work)
    key = small_run._key(app)
    digest, cache = small_assets.verify(work, key)
    if cache.total() != unique.total():
        raise ValueError("Unverified extra files in cache")
    flags = (work / ".ready").read_text().split()[1:-1]
    langs = [lang for lang in flags if lang in small_run.LANGUAGES]
    expected = list(langs)
    if "zh" in langs and "zh_graph/single" in names:
        expected.append("single-zh")
    native = "native" in distribution
    if native:
        expected.append("native")
    if (
        flags != expected
        or not langs
        or len(langs) != len(set(langs))
        or set(langs) != set(copied) - {"shared"}
        or native != ("native" in cache)
    ):
        raise ValueError("Inconsistent prepared languages or tool selection")
    app_blocks = app.stat().st_blocks * 512
    return {
        "distribution": {
            "bytes": distribution.total(),
            "allocated_regular_bytes": app_blocks,
            "by_kind": distribution,
            "by_language": by_language,
            "sha256": key,
            "speech_tools": "bundled" if native else "external",
        },
        "cache": {
            "bytes": cache.total(),
            "by_kind": cache,
            "by_language": unique,
            "bytes_if_copied": copied.total(),
            "by_language_if_copied": copied,
            "hardlink_savings": copied.total() - cache.total(),
            "allocated_regular_bytes": allocated,
            "symlinks": links,
            "sha256": digest,
        },
        "temporary_source_zip_bytes": temporary_zip,
        "package_plus_cache_bytes": distribution.total() + cache.total(),
        "package_plus_cache_allocated_regular_bytes": app_blocks + allocated,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("app", type=Path)
    parser.add_argument("work", type=Path)
    args = parser.parse_args()
    print(json.dumps(profile(args.app, args.work), indent=2, sort_keys=True))
