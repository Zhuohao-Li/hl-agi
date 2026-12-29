"""Resume the public-domain OpenSLR 11 four-gram archive using HTTP byte ranges."""

import argparse
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import file_digest
from http.client import HTTPException
from pathlib import Path
from time import sleep
from urllib.request import Request, urlopen

from .kaldi_full import CHECKSUMS
from .speech import CACHE

ARCHIVE = "4-gram.arpa.gz"
SIZE = 1_355_172_078
MIRRORS = ("www.openslr.org", "openslr.elda.org", "openslr.trmal.net")
CHUNK = 8 * 1024 * 1024


def _gaps(pieces):
    """Return disjoint half-open ranges missing from existing partial transfers."""
    offset = 0
    gaps = []
    for start, end in sorted(pieces):
        if not offset <= start <= end <= SIZE:
            raise ValueError("Overlapping or invalid byte ranges")
        gaps.extend((i, min(i + CHUNK, start)) for i in range(offset, start, CHUNK))
        offset = end
    gaps.extend((i, min(i + CHUNK, SIZE)) for i in range(offset, SIZE, CHUNK))
    return gaps


def _fetch(directory: Path, start: int, stop: int, mirror: int):
    part = directory / f"{start}.part"
    for attempt in range(6):
        offset = start + (part.stat().st_size if part.exists() else 0)
        if offset == stop:
            return
        host = MIRRORS[(mirror + attempt) % len(MIRRORS)]
        span = f"{offset}-{stop - 1}"
        request = Request(
            f"https://{host}/resources/11/{ARCHIVE}", headers={"Range": f"bytes={span}"}
        )
        try:
            with urlopen(request, timeout=45) as response:
                if (
                    response.status != 206
                    or response.headers.get("Content-Range") != f"bytes {span}/{SIZE}"
                ):
                    raise OSError(f"Unexpected range from {host}")
                with part.open("ab") as target:
                    while offset < stop:
                        data = response.read(min(65536, stop - offset))
                        if not data:
                            raise OSError("Incomplete range")
                        target.write(data)
                        offset += len(data)
            return
        except (OSError, HTTPException):
            if attempt == 5:
                raise
            sleep(min(2**attempt, 10))


def _verify(path):
    with path.open("rb") as source:
        if (
            path.stat().st_size != SIZE
            or file_digest(source, "md5").hexdigest() != CHECKSUMS[ARCHIVE]
        ):
            raise ValueError("OpenSLR 11 four-gram size or checksum mismatch")


def prepare(cache=CACHE / "full_lm", jobs=4):
    if not 1 <= jobs <= 6:
        raise ValueError("Use one to six simultaneous transfers")
    final = cache / ARCHIVE
    if final.exists():
        _verify(final)
        return final
    directory = cache / "ranges"
    directory.mkdir(parents=True, exist_ok=True)
    pieces = [(int(p.stem), int(p.stem) + p.stat().st_size) for p in directory.glob("*.part")]
    missing = _gaps(pieces)
    done = SIZE - sum(b - a for a, b in missing)
    print(f"Resuming at {done}/{SIZE} bytes", flush=True)
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = {
            pool.submit(_fetch, directory, a, b, i): b - a for i, (a, b) in enumerate(missing)
        }
        for future in as_completed(futures):
            future.result()
            done += futures[future]
            print(f"{done}/{SIZE} bytes", flush=True)
    merged = cache / f"{ARCHIVE}.partial"
    with merged.open("wb") as out:
        for path in sorted(directory.glob("*.part"), key=lambda p: int(p.stem)):
            if out.tell() != int(path.stem):
                raise ValueError("Noncontiguous download")
            with path.open("rb") as source:
                shutil.copyfileobj(source, out)
    _verify(merged)
    merged.replace(final)
    return final


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=4)
    print(prepare(jobs=parser.parse_args().jobs))
