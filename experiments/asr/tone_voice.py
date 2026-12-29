"""Add Mandarin pitch evidence to an existing compact voice's vowel states."""

import argparse
import struct
import zlib
from pathlib import Path

import numpy as np

from . import articulation, listen, pinyin_rules, tones
from .fit_speech import state_path
from .mixture import Mixture
from .pronounce import _mandarin
from .speech import CACHE, tokens

# Semitone change from 40 ms before a frame to 40 ms after it.
_EDGES = (-4, -3, -2, -1.25, -0.6, -0.2, 0.2, 0.6, 1.25, 2, 3, 4)
_SHAPE = (len(_EDGES) + 1, 5, 3)  # pitch-change bin, lexical tone, vowel phase
_HEADER = struct.Struct("<4sI")


def _observations(samples, frames):
    # Acoustic windows start at i*80 and span 200 samples. Choose the nearest
    # pitch frame, centered at (i+1)*80, for each acoustic frame.
    measured = articulation.measure(samples)
    keys = ("f0", "voicing", "db")
    if len(measured["f0"]) < frames + 1:
        raise ValueError("Audio is shorter than the acoustic score matrix")
    pitch = tones.prepare({k: measured[k][1 : frames + 1] for k in keys})
    padded = np.pad(pitch.notes, 4, mode="edge")
    bins = np.searchsorted(_EDGES, padded[8:] - padded[:-8])
    return bins, pitch.confidence.astype("f")


def _marks(text, readings):
    """One byte per phone. Initial consonants have no tone score."""
    syllables = pinyin_rules.sandhi(tuple(readings[c] for c in text), text)
    marks = bytearray()
    for pinyin in syllables:
        marks.extend(bytes(len(_mandarin(pinyin[:-1])) - 1))
        marks.append(int(pinyin[-1]))
    return bytes(marks)


def _signature(model):
    # Bind the sidecar to the ordered dictionary and its original state IDs.
    digest = 0
    for label, word in zip(model[2], model[3], strict=True):
        digest = zlib.crc32(label.encode() + b"\0" + bytes(word), digest)
    return digest


class ToneVoice:
    """Keep the original dictionary costs and split vowel states by surface tone."""

    def __init__(self, model, marks, table):
        lang, params, _, words, _ = model
        if lang != "zh" or len(params) != 3:
            raise ValueError("Expected a Mandarin voice with context-independent phones")
        self.model = model
        self.states = params[0].shape[1]
        if (self.states - 1) % 3:
            raise ValueError("Expected silence followed by three states per phone")
        self.marks = bytes(marks)
        self.table = np.asarray(table, dtype=np.float32)
        if self.table.shape != _SHAPE or not np.isfinite(self.table).all():
            raise ValueError("Invalid pitch likelihood table")
        if len(self.marks) * 3 != sum(map(len, words)) or any(t > 5 for t in self.marks):
            raise ValueError("Invalid phone tones")
        self.words = []
        offset = 0
        for word in words:
            if not word or len(word) % 3 or min(word) <= 0 or max(word) >= self.states:
                raise ValueError("Expected three states per phone")
            expanded = []
            for j in range(0, len(word), 3):
                tone = self.marks[offset]
                offset += 1
                # Leave neutral tones and unmarked initials on their original paths.
                shift = tone * self.states if tone < 5 else 0
                expanded.extend(s + shift for s in word[j : j + 3])
            self.words.append(tuple(expanded))

    def extend(self, model, extra_tones):
        """Reuse the tone table with additional single-character dictionary entries."""
        n = len(self.words)
        labels, paths = model[2:4]
        if list(labels[:n]) != list(self.model[2]) or list(paths[:n]) != list(self.model[3]):
            raise ValueError("Expected an unchanged dictionary prefix")
        marks = bytearray(self.marks)
        for label, word, tone in zip(labels[n:], paths[n:], extra_tones, strict=True):
            if len(label) != 1 or len(word) not in (3, 6) or not 1 <= tone <= 5:
                raise ValueError("Expected one character and one tone in 1..5")
            if len(word) == 6:
                marks.append(0)
            marks.append(tone)
        return ToneVoice(model, marks, self.table)

    def transform(self, cost, samples):
        """Return a new score matrix and word paths for the same decoder and penalties."""
        cost = np.asarray(cost, dtype=np.float32)
        if cost.ndim != 2 or cost.shape[1] != self.states or not len(cost):
            raise ValueError("Expected one column per original acoustic state")
        bins, reliability = _observations(samples, len(cost))
        # Weight 2 balances the pitch log likelihood ratio with the MFCC costs.
        pitch = self.table[bins, :4] * (2 * reliability[:, None, None])
        out = np.tile(cost, (1, 5))
        blocks = out.reshape(len(cost), 5, self.states)[:, 1:, 1:]
        blocks.reshape(len(cost), 4, -1, 3)[:] += pitch[:, :, None, :]
        return out, self.words

    def predict(self, samples, search=listen.decode):
        def decode(cost, words, penalty):
            expanded, paths = self.transform(cost, samples)
            return search(expanded, paths, penalty)

        return listen.predict(self.model, samples, decode)

    def dump(self):
        """Store Q6 signed log ratios and phone tones without a runtime dictionary lookup."""
        quantized = np.rint(self.table * 64).clip(-127, 127).astype(np.int8)
        return _HEADER.pack(b"HLT1", _signature(self.model)) + zlib.compress(
            quantized.tobytes() + self.marks, 9
        )

    @classmethod
    def load(cls, model, data):
        if len(data) < _HEADER.size or _HEADER.unpack_from(data) != (b"HLT1", _signature(model)):
            raise ValueError("Tone data does not match the voice dictionary")
        try:
            raw = zlib.decompress(data[_HEADER.size :])
        except zlib.error as exc:
            raise ValueError("Corrupt tone data") from exc
        n = int(np.prod(_SHAPE))
        table = np.frombuffer(raw, np.int8, n).reshape(_SHAPE).astype("f") / 64
        return cls(model, raw[n:], table)


def fit(model, train, readings):
    """Estimate tone-specific pitch change from forced training alignments only."""
    if model[0] != "zh" or len(model[1]) != 3:
        raise ValueError("Expected a Mandarin voice with context-independent phones")
    gmm = Mixture(*model[1])
    labels, words = model[2:4]
    paths = {
        _mandarin(readings[label][:-1]): word
        for label, word in zip(labels, words, strict=True)
        if len(label) == 1
    }
    table = {}
    for char, reading in readings.items():
        phones = _mandarin(reading[:-1])
        if phones in paths:
            table[char] = paths[phones]

    # A small uniform pseudocount keeps poorly observed bins finite.
    counts = np.full(_SHAPE, 10.0)
    for path, transcript, *_ in train:
        chars = tokens(transcript, "zh")
        if not chars or any(ch not in table for ch in chars):
            continue
        samples = listen.read_wav(path)
        x = listen.features(samples, None)
        seq = state_path(chars, table)
        if len(x) < np.count_nonzero(seq):
            continue
        labels_by_frame = gmm.labels([(x, seq)])
        speech = labels_by_frame != 0
        # Three distinct state IDs per phone make each non-silent run one
        # transcript position even when adjacent syllables have the same sound.
        states = labels_by_frame[speech]
        positions = np.cumsum(np.r_[True, np.diff(states) != 0]) - 1
        marks = np.frombuffer(_marks("".join(chars), readings), np.uint8)
        if positions[-1] + 1 != 3 * len(marks):
            raise ValueError("Phone alignment and tone markings disagree")
        bins, confidence = _observations(samples, len(x))
        tone = marks[positions // 3]
        keep = (tone != 0) & (confidence[speech] > 0.25)
        np.add.at(counts, (bins[speech][keep], tone[keep] - 1, positions[keep] % 3), 1)

    # Compare each tone's conditional likelihood with the average across tones.
    probability = counts / counts.sum(axis=0)
    scores = np.log(probability.mean(axis=1, keepdims=True) / probability)
    marks = b"".join(_marks(label.replace(" ", ""), readings) for label in labels)
    return ToneVoice(model, marks, scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("voice", type=Path, nargs="?", default=CACHE / "zh-wide.hlc")
    args = parser.parse_args()
    from .aishell_train import records

    model = listen.load(args.voice.read_bytes())
    rows = records()
    train = (r for r in rows if r[2] != rows[-1][2])
    data = fit(model, train, pinyin_rules.entries()).dump()
    out = args.voice.with_suffix(".tones")
    out.write_bytes(data)
    print(out.name, len(data), "bytes")


if __name__ == "__main__":
    main()
