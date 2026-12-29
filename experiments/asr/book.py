"""An editable, local pronunciation dictionary. No waveform storage or model service."""

import struct
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .acoustic import RATE, features
from .match import distances

DEFAULT = Path(__file__).resolve().parents[2] / ".cache/asr/voice.bin"
MAGIC = b"HLV1"
LIMIT = 10  # independent budget per spelling and dialect
HEADER = struct.Struct("<HBH")  # UTF-8 text bytes, dialect bytes, frames


def pack(x: np.ndarray) -> bytes:
    """Quantize signed features in steps of eight and put two in each byte."""
    nibble = (np.rint(x.ravel() / 8).clip(-8, 7) + 8).astype(np.uint8)
    if len(nibble) % 2:
        nibble = np.append(nibble, np.uint8(0))
    return (nibble[::2] | (nibble[1::2] << 4)).tobytes()


def unpack(data: bytes, frames: int) -> np.ndarray:
    raw = np.frombuffer(data, np.uint8)
    values = np.column_stack((raw & 15, raw >> 4)).ravel()[: frames * 13].astype(np.int8)
    return ((values - 8) * 8).reshape(frames, 13)


def normalize(x: np.ndarray) -> np.ndarray:
    # Suppress a speaker's steady spectral color, keeping a fifth of the
    # mean so that even an almost stationary vowel retains some identity.
    z = x.copy()
    z[:, :10] = np.rint(x[:, :10] - 0.8 * x[:, :10].mean(axis=0))
    return z


def encode(samples: np.ndarray) -> np.ndarray:
    if len(samples) > RATE * 6:
        raise ValueError("Use a clip of at most six seconds")
    return features(samples)


@dataclass(frozen=True)
class Example:
    text: str
    tag: str
    frames: int
    data: bytes

    def __post_init__(self):
        if not self.text.strip() or len(self.text) > 80 or len(self.tag) > 24:
            raise ValueError("Expected a label of 1–80 characters and a tag of at most 24")
        if not 2 <= self.frames <= 400 or len(self.data) != (self.frames * 13 + 1) // 2:
            raise ValueError("Invalid acoustic template")

    def vector(self):
        return normalize(unpack(self.data, self.frames))

    def dump(self):
        word = self.text.encode()
        group = self.tag.encode()
        return HEADER.pack(len(word), len(group), self.frames) + word + group + self.data


class Book:
    def __init__(self):
        self.items: list[Example] = []

    def teach(self, label: str, code: np.ndarray, tag: str = ""):
        """Remember a new pronunciation. Re-labelling the same sample corrects it."""
        new = Example(label.strip(), tag.strip(), len(code), pack(code))
        entries = [x for x in self.items if (x.frames, x.data) != (new.frames, new.data)]
        same = [x for x in entries if x.text == new.text and x.tag == new.tag]
        if len(same) >= LIMIT:
            entries.remove(same[0])
        self.items = entries + [new]

    def rank(self, code: np.ndarray, tag: str = "") -> list[tuple[str, float]]:
        choices = [x for x in self.items if not tag or x.tag == tag or x.tag.startswith(tag + "-")]
        if not choices:
            return []
        query = normalize(unpack(pack(code), len(code)))
        costs = distances(query, [x.vector() for x in choices])
        best = {}
        for x, score in zip(choices, costs, strict=True):
            best[x.text] = min(best.get(x.text, float("inf")), float(score))
        return sorted(best.items(), key=lambda r: (r[1], r[0]))

    def dump(self) -> bytes:
        return MAGIC + b"".join(item.dump() for item in self.items)

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as folder:
            tmp = Path(folder) / "voice.bin"
            tmp.write_bytes(self.dump())
            tmp.chmod(0o600)
            tmp.replace(path)

    @classmethod
    def load(cls, path: Path):
        book = cls()
        if not path.exists():
            return book
        raw = path.read_bytes()
        if not raw.startswith(MAGIC):
            raise ValueError("Unknown voice dictionary format")
        pos = len(MAGIC)
        while pos < len(raw):
            if len(raw) - pos < HEADER.size:
                raise ValueError("Incomplete template header")
            a, b, n = HEADER.unpack_from(raw, pos)
            pos += HEADER.size
            label = raw[pos : pos + a].decode()
            pos += a
            tag = raw[pos : pos + b].decode()
            pos += b
            size = (n * 13 + 1) // 2
            book.items.append(Example(label, tag, n, raw[pos : pos + size]))
            pos += size
        return book
