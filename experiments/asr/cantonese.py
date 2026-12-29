"""Two Cantonese speakers, one dictionary syllable per digit and speaker.

Enrollment: 粵音資料集叢 (kt), CC BY 4.0. Test: Cameron Wong, GPL-3.0-or-later.
The latter are human-recorded source units for Ekho, not synthesized utterances.
Both sets are converted to mono 16 kHz PCM for this small cross-source check.
https://github.com/jyutnet/jyutnet-cantonese-syllables
https://huggingface.co/datasets/real-ssb22/cameron-voice
"""

import shutil
import subprocess
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

CACHE = Path(__file__).resolve().parents[2] / ".cache" / "asr" / "dialect"
KT = "63cfcef984350adf691b4bef0a0c067f755d3993"
WONG = "6a3d8199d9f21830d65b7f3df806009f91e58d84"
SOURCE_SHA256 = "42c73b3e8a73dcb97a373c0e268892f14136d8ce6ddccc05ddb3d104c9b14dea"
JYUTPING = ["ling4", "jat1", "ji6", "saam1", "sei3", "ng5", "luk6", "cat1", "baat3", "gau2"]
FINALS = ["ing", "at", "i", "aam", "ei", "ng", "uk", "at", "aat", "au"]
type Record = tuple[Path, str, str, str]


def _manifest() -> list[Record]:
    return [
        (CACHE / speaker / f"{digit}.wav", digit, speaker, split)
        for speaker, split in (("kt", "enroll"), ("wong", "test"))
        for digit in "0123456789"
    ]


def _source(row: Record) -> tuple[Path, str]:
    _, digit, speaker, _ = row
    reading = JYUTPING[int(digit)]
    if speaker == "kt":
        url = (
            f"https://raw.githubusercontent.com/jyutnet/jyutnet-cantonese-syllables/{KT}/"
            f"sound/kt/{FINALS[int(digit)]}/{reading[-1]}/{reading}.opus"
        )
    else:
        url = (
            f"https://huggingface.co/datasets/real-ssb22/cameron-voice/resolve/{WONG}/"
            f"jyutping-wong/{reading}.wav"
        )
    return CACHE / "src" / speaker / url.rsplit("/", 1)[1], url


def _digest(items) -> str:
    digest = sha256()
    for path, key in items:
        digest.update(key.encode() + b"\0" + sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def _wav_digest(rows: list[Record]) -> str:
    return _digest((path, f"{speaker}/{digit}") for path, digit, speaker, _ in rows)


def records() -> list[Record]:
    """Load the fixed speaker split without network access or automatic downloads."""
    rows = _manifest()
    try:
        if _digest(map(_source, rows)) != SOURCE_SHA256:
            raise ValueError("Cantonese source recordings changed")
        if _wav_digest(rows) != (CACHE / "converted.sha256").read_text().strip():
            raise ValueError("Converted Cantonese WAV files changed")
    except FileNotFoundError as exc:
        raise FileNotFoundError("Run python -m experiments.asr.cantonese") from exc
    return rows


def _convert(source: Path, target: Path) -> None:
    if shutil.which("afconvert"):
        args = ["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", source, target]
    elif shutil.which("ffmpeg"):
        args = [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-i",
            source,
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            target,
        ]
    else:
        raise RuntimeError("Decoding the Opus recordings requires macOS afconvert or FFmpeg")
    subprocess.run(args, check=True)


def prepare() -> None:
    try:
        records()
        return
    except (FileNotFoundError, ValueError):
        pass
    rows = _manifest()
    for source, url in map(_source, rows):
        if not source.exists():
            source.parent.mkdir(parents=True, exist_ok=True)
            with urlopen(url, timeout=30) as response:
                source.write_bytes(response.read())
    if _digest(map(_source, rows)) != SOURCE_SHA256:
        raise ValueError(f"Source SHA-256 mismatch. Check the original files in {CACHE / 'src'}")
    with TemporaryDirectory(dir=CACHE) as temp:
        for row in rows:
            target = row[0]
            target.parent.mkdir(exist_ok=True)
            output = Path(temp) / target.name
            _convert(_source(row)[0], output)
            output.replace(target)
    # Different decoders can round PCM samples differently. Pin the original
    # recordings across platforms and check converted files against this run.
    (CACHE / "converted.sha256").write_text(_wav_digest(rows) + "\n")


if __name__ == "__main__":
    prepare()
    print(f"Verified {len(records())} Cantonese clips in {CACHE} (10 kt, 10 Wong)")
