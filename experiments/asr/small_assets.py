"""Fingerprint a prepared decoder and measure its expanded disk footprint."""

import hashlib
import json
import os
from collections import Counter
from pathlib import Path


def inspect(work, flags):
    """Count each regular file once. Bind internal links to their relative target."""
    work = Path(work).resolve()
    records = []
    sizes = Counter()
    seen = {}
    for folder in ("asr", "kaldi", "recipes", "native"):
        root = work / folder
        if root.is_symlink():
            raise ValueError(f"Linked decoder directory: {folder}")
        for file in sorted(root.rglob("*")):
            name = file.relative_to(work).as_posix()
            if file.is_symlink():
                target = file.resolve(strict=True)
                if not target.is_relative_to(work):
                    raise ValueError(f"External decoder link: {name}")
                records.append([name, "link", target.relative_to(work).as_posix()])
            elif file.is_file() and file.name != ".DS_Store":
                # A non-executable command can silently fall through to the
                # host PATH. All WSJ scripts are installed with mode 0755.
                if name.startswith("recipes/egs/wsj/s5/") and not os.access(file, os.X_OK):
                    raise ValueError(f"Decoder script is not executable: {name}")
                stat = file.stat()
                identity = stat.st_dev, stat.st_ino
                if identity not in seen:
                    with file.open("rb") as f:
                        seen[identity] = hashlib.file_digest(f, "sha256").hexdigest()
                    group = {
                        "HCLG.fst": "search",
                        "G.carpa": "rescoring",
                        "final.mdl": "acoustic",
                        "final.alimdl": "acoustic",
                    }.get(file.name, "other")
                    sizes["native" if folder == "native" else group] += stat.st_size
                records.append([name, stat.st_size, seen[identity]])
                if folder == "native":
                    records[-1].append(stat.st_mode & 0o111)
    digest = hashlib.sha256(json.dumps([flags, records], separators=(",", ":")).encode())
    return "assets=" + digest.hexdigest(), sizes


def verify(work, key):
    """Verify the entire cache on demand, outside the single-WAV latency path."""
    marker = Path(work) / ".ready"
    parts = marker.read_text().split()
    if len(parts) < 3 or parts[0] != key or not parts[-1].startswith("assets="):
        raise ValueError("Wrong package or missing decoder fingerprint")
    actual, sizes = inspect(work, parts[:-1])
    if actual != parts[-1]:
        raise ValueError("Prepared decoder files have changed")
    sizes["other"] += marker.stat().st_size
    return actual.removeprefix("assets="), sizes
