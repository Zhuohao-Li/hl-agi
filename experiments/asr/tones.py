"""Handwritten Mandarin tone contours for 10 ms pitch observations."""

from dataclasses import dataclass
from operator import index

import numpy as np


@dataclass(frozen=True, slots=True)
class Pitch:
    """Pitch in semitones, relative register and reliability for one recording."""

    notes: np.ndarray
    register: np.ndarray
    confidence: np.ndarray


def _windows(x, radius):
    return np.lib.stride_tricks.sliding_window_view(np.pad(x, radius, mode="edge"), 2 * radius + 1)


def prepare(features) -> Pitch:
    """Prepare once per recording when scoring many competing syllable boundaries."""
    if isinstance(features, Pitch):
        return features
    hz, voice, db = (np.asarray(features[k], dtype=float) for k in ("f0", "voicing", "db"))
    if hz.ndim != 1 or voice.shape != hz.shape or db.shape != hz.shape:
        raise ValueError("Expected matching one-dimensional f0, voicing and db tracks")
    # Softly gate weak periodicity and low energy. Missing pitch contributes no evidence.
    usable = (hz > 0) & np.isfinite(hz) & np.isfinite(voice) & np.isfinite(db)
    certainty = np.clip((voice - 0.4) / 0.4, 0, 1) * np.clip((db + 45) / 25, 0, 1)
    confidence = np.where(usable & (certainty > 0.1), certainty, 0.0)
    valid = np.flatnonzero(confidence)
    if not len(valid):
        return Pitch(np.zeros_like(hz), np.zeros_like(hz), confidence)

    # Interpolate only to estimate local slopes. Unvoiced frames still have zero weight.
    notes = np.interp(np.arange(len(hz)), valid, 12 * np.log2(hz[valid]))
    notes = np.median(_windows(notes, 1), axis=1)  # reject isolated octave jumps
    notes = _windows(notes, 1) @ np.array([0.25, 0.5, 0.25])
    low, high = np.percentile(notes[valid], [10, 90])
    # A six-semitone minimum range keeps small pitch jitter from filling the register.
    register = np.clip((notes - (low + high) / 2) / max(3, (high - low) / 2), -1, 1)
    return Pitch(notes, register, confidence)


def frame_costs(features) -> np.ndarray:
    """Return costs for tones 0..5. Unknown, neutral and unvoiced have cost 0.5."""
    track = prepare(features)
    costs = np.full((len(track.notes), 6), 0.5, dtype=np.float32)
    if not len(costs):
        return costs

    # Two semitones over 80 ms count as a strong local rise or fall.
    around = _windows(track.notes, 10)
    slope = np.clip((around[:, 14] - around[:, 6]) / 2, -1, 1)
    # A third-tone trough needs higher pitch on both sides. Credit nearby frames
    # on both arms of the dip so that local slopes alone do not split it in two.
    depth = np.minimum(around[:, 0], around[:, -1]) - track.notes
    dip = np.clip(_windows(depth, 7).max(axis=1) / 2, 0, 1)
    high = (track.register + 1) / 2
    mismatch = np.column_stack(
        (
            0.6 * np.abs(slope) + 0.4 * (1 - high),
            0.43 * (1 - slope) + 0.14 * dip,
            (0.3 + 0.7 * high) * (1 - 0.85 * dip),
            0.43 * (1 + slope) + 0.14 * dip,
        )
    )
    costs[:, 1:5] += track.confidence[:, None] * (mismatch - 0.5)
    return costs


# Five equally spaced observations of the voiced nucleus, on a low (-1) to high
# (+1) scale. The last contour covers a low third tone without a final rise.
_CONTOURS = np.array(
    [
        [1, 1, 1, 1, 1],
        [0, -0.05, 0.1, 0.5, 1],
        [-0.5, -0.9, -1, -0.4, 0.5],
        [1, 0.75, 0.25, -0.5, -1],
        [-0.5, -0.8, -1, -1, -1],
    ]
)


def syllable_costs(features, start, end) -> np.ndarray:
    """Score all tones over [start, end), trimming unvoiced onsets and codas."""
    track = prepare(features)
    start, end = index(start), index(end)
    if not 0 <= start <= end <= len(track.notes):
        raise ValueError("Invalid syllable frame interval")
    costs = np.full(6, 0.5)
    confidence = track.confidence[start:end]
    voiced = np.flatnonzero(confidence)
    if len(voiced) < 3:
        return costs

    first, last = voiced[0], voiced[-1]
    contour = np.interp(np.linspace(first, last, 5), voiced, track.register[start:end][voiced])
    # Give shape more weight than absolute register, especially for isolated words.
    residual = contour - _CONTOURS
    offset = residual.mean(axis=1)
    shape = np.abs(residual - offset[:, None]).mean(axis=1)
    mismatch = 0.8 * shape + 0.2 * np.abs(offset)
    # A rising tone can start with a small dip. A substantial interior
    # minimum favors a full third tone. A low half-third need not turn.
    depth = min(contour[0], contour[-1]) - contour[1:-1].min()
    turn = np.clip((depth - 0.15) / 0.5, 0, 1)
    mismatch[1] += 0.25 * turn
    mismatch[2] = min(mismatch[2] + 0.25 * (1 - turn), mismatch[4])
    support = confidence[first : last + 1].sum() / max(8, last - first + 1)
    costs[1:5] += support * (np.minimum(1, mismatch[:4]) - 0.5)
    return costs


def syllable_cost(features, start, end, tone) -> float:
    """Scalar tone mismatch for a hypothesized syllable in 10 ms frame units."""
    tone = index(tone)
    if not 0 <= tone <= 5:
        raise ValueError("Tone must be in 0..5")
    return float(syllable_costs(features, start, end)[tone])


def third_tone_sandhi(tones):
    """Within one word, realize a third tone before another third tone as a rise."""
    tones = tuple(tones)
    return tuple(2 if tones[i : i + 2] == (3, 3) else tone for i, tone in enumerate(tones))
