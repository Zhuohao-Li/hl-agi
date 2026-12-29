"""Prepare the Free Spoken Digit Dataset with python -m experiments.asr.fsdd.

Source: Jakobovski and the FSDD contributors, unmodified English digit recordings.
https://github.com/Jakobovski/free-spoken-digit-dataset
CC BY-SA 4.0: https://creativecommons.org/licenses/by-sa/4.0/
"""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

REVISION = "26eb9aaf76e81b692f806f9140c2d2777410d7a1"
URL = f"https://codeload.github.com/Jakobovski/free-spoken-digit-dataset/zip/{REVISION}"
ARCHIVE_SHA256 = "beaca4fb849cad13103b2cffba913b3d7fdb5f15222da4ddd07187b3c38a757a"
WAV_SHA256 = "1a29b4383c632f27fcee6b018f8ff206e7690635e04dc6bd87189d5de7776e60"
CACHE = Path(__file__).resolve().parents[2] / ".cache" / "asr" / "fsdd"
SPEAKERS = ("george", "jackson", "lucas", "nicolas", "theo", "yweweler")
type Record = tuple[Path, str, str, int]


def _manifest() -> list[Record]:
    # Each repetition is a balanced block of 60 utterances. Keep numeric order.
    return [
        (CACHE / f"{digit}_{speaker}_{index}.wav", digit, speaker, index)
        for index in range(50)
        for speaker in SPEAKERS
        for digit in "0123456789"
    ]


def records() -> list[Record]:
    """Read the verified local corpus as (path, digit, speaker, repetition)."""
    rows = _manifest()
    digest = sha256()
    for path, *_ in rows:
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Run python -m experiments.asr.fsdd")
        digest.update(path.name.encode() + b"\0" + sha256(path.read_bytes()).digest())
    if digest.hexdigest() != WAV_SHA256:
        raise ValueError("FSDD recordings changed. Run python -m experiments.asr.fsdd")
    return rows


def split(shots: int = 45) -> tuple[list[Record], list[Record]]:
    """Return enrollment then test. Shots count examples per digit per speaker."""
    if not 1 <= shots <= 45:
        raise ValueError("shots must be between 1 and 45")
    rows = records()
    return [r for r in rows if 5 <= r[3] < 5 + shots], [r for r in rows if r[3] < 5]


def prepare() -> None:
    """Fetch the pinned archive and materialize only known WAV paths."""
    try:
        records()
        return
    except (FileNotFoundError, ValueError):
        pass
    with urlopen(URL, timeout=90) as response:
        data = response.read()
    if sha256(data).hexdigest() != ARCHIVE_SHA256:
        raise ValueError("FSDD archive SHA-256 mismatch")
    CACHE.mkdir(parents=True, exist_ok=True)
    with ZipFile(BytesIO(data)) as archive:
        for path, *_ in _manifest():
            path.write_bytes(
                archive.read(f"free-spoken-digit-dataset-{REVISION}/recordings/{path.name}")
            )
    records()


if __name__ == "__main__":
    prepare()
    print(f"Verified FSDD {REVISION} in {CACHE} (2,700 enrollment, 300 test)")
