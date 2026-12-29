"""Optional speaker-specific online corrections. Keep the base voice read-only."""

import argparse
import hashlib
import struct
import zlib
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from . import listen
from .align import align
from .mixture import Mixture
from .speech import tokens


class Unalignable(ValueError):
    """Unable to map this correction to the voice's state sequence."""


def transcript_path(phrases, words):
    """Maximize covered tokens, then prefer fewer uninterrupted pronunciations."""
    best = {0: (0, 0, [0])}
    for start in range(len(words)):
        unknown, count, path = best[start]
        for end in range(start + 1, min(len(words), start + 4) + 1):
            key = tuple(words[start:end])
            if key not in phrases and end != start + 1:
                continue
            # Unknown words take at least six frames but never update the model.
            step = phrases.get(key, (-1,) * 6)
            score = (unknown + int(key not in phrases), count + 1)
            if end not in best or score < best[end][:2]:
                best[end] = (*score, [*path, *step, 0])
    unknown, _, path = best[len(words)]
    if unknown == len(words):
        raise Unalignable("No known pronunciation in this correction")
    return np.array(path, np.int32), unknown


class Speaker:
    def __init__(self, voice, path):
        self.digest = hashlib.sha256(voice).hexdigest()
        self.path = Path(path)
        self.lang, params, labels, self.words, self.penalty = listen.load(voice)
        self.phrases = {
            tuple(label.split()): seq for label, seq in zip(labels, self.words, strict=True)
        }
        self.labels = labels
        self.base = Mixture(*params[:3])
        if len(params) > 3:
            full = Mixture(
                *(
                    np.concatenate([a, b], axis=1)
                    for a, b in zip(params[:3], params[3], strict=True)
                )
            )
        else:
            full = self.base
        self.background = full
        self.group = np.arange(full.s)
        if len(params) > 3:
            # The first byte of each 22-byte neighbor correction is the
            # base state. All pronunciations share that state's speaker shift.
            data = zlib.decompress(voice[4:])
            offset = 8 + struct.unpack_from("<I", data, 2)[0]
            self.group[self.base.s :] = np.frombuffer(
                data, "u1", offset=offset, count=22 * (full.s - self.base.s)
            )[::22]
        # The narrower English updates leave derivative coefficients unchanged.
        self.d = 39 if self.lang == "zh" else 13
        self.mass = np.zeros(self.base.s, dtype="<u2")
        self.shift = np.zeros((self.base.s, self.d), "f")
        if self.path.exists():
            raw = zlib.decompress(self.path.read_bytes())
            if (
                raw[:32] != bytes.fromhex(self.digest)
                or len(raw) != 32 + (self.d + 2) * self.base.s
            ):
                raise ValueError("This speaker profile belongs to a different voice")
            self.mass = np.frombuffer(raw, "<u2", self.base.s, 32)
            self.shift = (
                np.frombuffer(raw, "i1", offset=32 + 2 * self.base.s)
                .reshape(-1, self.d)
                .astype("f")
                / 64
            )
        self._apply()

    def _apply(self):
        m = self.background
        means = m.mean.copy()
        means[:, :, : self.d] += self.shift[self.group]
        self.model = Mixture(means, m.variance, m.weight)

    def predict(self, samples, search=listen.decode):
        x = listen.features(samples, self.base)
        model = self.model
        cost = np.vstack([model(x[i : i + 96]) for i in range(0, len(x), 96)])
        path = search(cost, self.words, self.penalty)
        return (" " if self.lang == "en" else "").join(
            self.labels[i] if self.lang == "en" else self.labels[i].replace(" ", "") for i in path
        )

    def correct(self, samples, text):
        path, unknown = transcript_path(self.phrases, tokens(text, self.lang))
        x = listen.features(samples, self.base)
        if np.count_nonzero(path) > len(x):
            raise Unalignable("Too little speech for the corrected text")
        if unknown:
            # A filler can match any base phone at a surcharge. Remove filler
            # frames entirely before accumulating speaker-specific observations.
            ids, sub = np.unique(np.maximum(path, 0), return_inverse=True)
            cost = self.model(x, ids)
            filler = self.base(x).min(1) + 4
            sub[path < 0] = len(ids)
            states = align(np.column_stack((cost, filler)), sub)
            known = states < len(ids)
            x, states = x[known], ids[states[known]]
        else:
            states = self.model.labels([(x, path)])
        # Average residuals relative to the frozen background. Share a single
        # cepstral correction across all components and neighboring phones.
        m = self.background
        xx = np.column_stack((x * x, x))
        cost = np.einsum("td,ktd->kt", xx, m.linear[:, states]) + m.offset[:, states]
        resp = np.exp(cost.min(0) - cost)
        resp /= resp.sum(0)
        residual = x[:, : self.d] - (resp[:, :, None] * m.mean[:, states, : self.d]).sum(0)
        group = self.group[states]
        delta = np.zeros_like(self.shift)
        np.add.at(delta, group, residual)
        counts = np.bincount(group, minlength=self.base.s)
        prior = self.mass.astype("f")[:, None] + 16
        updated = (self.shift * prior + delta) / (prior + counts[:, None])
        q = np.rint(updated * 64).clip(-127, 127).astype("i1")
        self.shift = q.astype("f") / 64
        self.mass = np.minimum(65535, counts + self.mass).astype("<u2")
        self._apply()
        raw = bytes.fromhex(self.digest) + self.mass.tobytes() + q.tobytes()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=self.path.parent, delete=False) as f:
            f.write(zlib.compress(raw, 9))
        Path(f.name).replace(self.path)
        return unknown


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("voice", type=Path)
    parser.add_argument("profile", type=Path)
    parser.add_argument("wav", type=Path)
    parser.add_argument(
        "--correct", help="Apply the given transcript after printing the prediction"
    )
    args = parser.parse_args()
    if args.profile.resolve() in (args.voice.resolve(), args.wav.resolve()):
        parser.error("Choose a separate profile path")
    try:
        user = Speaker(args.voice.read_bytes(), args.profile)
        samples = listen.read_wav(args.wav)
        print(user.predict(samples), flush=True)
        if args.correct is not None:
            skipped = user.correct(samples, args.correct)
            print(
                f"Updated {args.profile}, {args.profile.stat().st_size} bytes, skipped {skipped} unknown tokens"
            )
    except (OSError, ValueError, zlib.error) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
