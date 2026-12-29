"""Learn short spoken labels from scratch. Keep only compact, useful corrections."""

from collections import Counter

import numpy as np

from .book import HEADER, Book, Example, encode, pack, unpack
from .match import distances

BUDGET = 8192
MAGIC = b"HLO1"  # 30 ms stride, distinct from the 15 ms HLV1 dictionary


def _code(samples):
    x = encode(samples)
    if len(x) <= 3:  # need at least two frames
        return x
    padded = np.pad(x.astype(np.float32), ((1, 1), (0, 0)), mode="edge")
    smooth = (padded[:-2] + 2 * padded[1:-1] + padded[2:]) / 4
    return np.rint(smooth[::2]).astype(np.int8)


def _vector(data, frames):
    # Reconstruct the slopes only when matching. They cost no space on disk.
    x = unpack(data, frames).astype(np.float32)
    x[:, :10] -= 0.5 * x[:, :10].mean(axis=0)
    p = np.pad(x, ((2, 2), (0, 0)), mode="edge")
    slope = (p[3:-1] - p[1:-3] + 2 * (p[4:] - p[:-4])) / 10
    x = np.column_stack((x, 2 * slope))
    x /= np.maximum(1, np.linalg.norm(x, axis=1, keepdims=True))
    return np.rint(64 * x).astype(np.int8)


class Templates:
    def __init__(self):
        self._book = Book()

    @property
    def items(self) -> list[Example]:
        return self._book.items

    def _rank(self, code):
        query = _vector(pack(code), len(code))
        refs = [_vector(item.data, item.frames) for item in self.items]
        best = {}
        for item, score in zip(self.items, distances(query, refs), strict=True):
            best[item.text] = min(best.get(item.text, float("inf")), float(score))
        return sorted((score, label) for label, score in best.items())

    def rank(self, samples: np.ndarray) -> list[tuple[float, str]]:
        """Rank distinct labels by DTW distance. An empty dictionary returns []."""
        return self._rank(_code(samples))

    def correct(self, samples: np.ndarray, label: str) -> bool:
        """Save a miss or a close call. Compare different labels, not duplicate takes."""
        label = label.strip()
        if not label or len(label) > 80:
            raise ValueError("Expected a label of 1–80 characters")
        code = _code(samples)
        ranked = self._rank(code)
        close = len(ranked) > 1 and ranked[0][0] > 0.9 * ranked[1][0]
        if ranked and ranked[0][1] == label and not close:
            return False
        self._book.teach(label, code)
        while len(self.dump()) > BUDGET:
            # Evict the oldest take of the most represented word first.
            counts = Counter(item.text for item in self.items)
            self.items.remove(max(self.items, key=lambda item: counts[item.text]))
        return True

    def dump(self) -> bytes:
        return (
            MAGIC
            + len(self.items).to_bytes(2, "little")
            + b"".join(item.dump() for item in self.items)
        )

    @classmethod
    def restore(cls, blob: bytes):
        if not 6 <= len(blob) <= BUDGET or not blob.startswith(MAGIC):
            raise ValueError("Invalid online template dictionary")
        model = cls()
        pos = 6
        for _ in range(int.from_bytes(blob[4:6], "little")):
            if pos + HEADER.size > len(blob):
                raise ValueError("Missing template header")
            size, tag_size, frames = HEADER.unpack_from(blob, pos)
            pos += HEADER.size
            if tag_size or frames > 200:
                raise ValueError("Invalid online template")
            label = blob[pos : pos + size].decode()
            pos += size
            end = pos + (13 * frames + 1) // 2
            model.items.append(Example(label, "", frames, blob[pos:end]))
            pos = end
        if pos != len(blob):
            raise ValueError("Unexpected template bytes")
        return model
