"""Recognize one of ten English digits or Mandarin words, then optionally learn."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

import numpy as np

from . import (
    acoustic,
    arpabet,
    articulation,
    english_rules,
    mandarin_rules,
    pinyin_rules,
    tones,
    word_path,
)
from .online_match import Templates

WORDS = {
    "en": tuple(arpabet.digits()),
    "zh": ("一些", "公司", "列表", "发展", "可能", "大学", "奥地利", "学院", "政府", "日本"),
}


class Prediction(NamedTuple):
    rules: str
    templates: str
    combined: str


def _mandarin(features):
    readings = pinyin_rules.manual()
    paths, syllables = {}, {}
    for word in WORDS["zh"]:
        pinyin = pinyin_rules.sandhi(tuple(readings[ch] for ch in word), word)
        parts = [(mandarin_rules.expand(s), int(s[-1])) for s in pinyin]
        paths[word] = tuple(phone for part, _ in parts for phone in part)
        syllables[word] = parts

    costs = mandarin_rules.costs(features)
    pitch = tones.prepare(features)
    scores = []
    for score, word in word_path.rank(costs, paths):
        if not np.isfinite(score):
            continue
        # Only the aligned syllable contributes pitch evidence. A missing
        # contour costs 0.5, so centering it leaves the phone score unchanged.
        alignment = word_path.best_path(costs, paths[word])
        offset = 0
        for part, tone in syllables[word]:
            stop = offset + len(part)
            frames = np.flatnonzero((alignment >= offset) & (alignment < stop))
            mismatch = tones.syllable_cost(pitch, frames[0], frames[-1] + 1, tone)
            score += len(frames) * (mismatch - 0.5)
            offset = stop
        scores.append((score, word))
    return sorted(scores)


def rules(samples: np.ndarray, lang: str) -> list[tuple[float, str]]:
    """Rank feasible commands from the signal alone, without saved examples."""
    features = articulation.measure(samples)
    if lang == "zh":
        return _mandarin(features)
    if lang != "en":
        raise ValueError("Expected en or zh")
    paths = {key: english_rules.expand(phones) for key, phones in arpabet.digits().items()}
    scores = word_path.rank(english_rules.costs(features), paths)
    return [(score, word) for score, word in scores if np.isfinite(score)]


def combine(phonetic, matched) -> str:
    """Combine the two rankings with fixed weights and no fitted calibration."""
    if not matched:
        return phonetic[0][1] if phonetic else ""
    if not phonetic or matched[0][0] == 0:
        return matched[0][1]
    # DTW compares 26 coordinates of vectors of length 64. Rescale its MSE
    # to approximately 1 - cosine. Use 0.5 for an unseen command and give one
    # standard deviation of this clip's rule costs 0.1 on the same scale.
    distance = {word: score * 26 / (2 * 64**2) for score, word in matched}
    spread = np.std([score for score, _ in phonetic])
    if not spread:
        return matched[0][1]
    weight = 0.1 / spread
    return min((distance.get(w, 0.5) + weight * score, w) for score, w in phonetic)[1]


def predict(samples: np.ndarray, lang: str, memory: Templates) -> Prediction:
    """Make all three decisions using only the memory available before feedback."""
    if lang not in WORDS:
        raise ValueError("Expected en or zh")
    matched = memory.rank(samples)
    if any(label not in WORDS[lang] for _, label in matched):
        raise ValueError("Use a separate memory file for each command language")
    phonetic = rules(samples, lang)
    return Prediction(
        phonetic[0][1] if phonetic else "",
        matched[0][1] if matched else "",
        combine(phonetic, matched),
    )


def _save(path: Path, data: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        file = Path(tmp) / "commands.bin"
        file.write_bytes(data)
        file.chmod(0o600)
        file.replace(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lang", choices=WORDS, required=True)
    parser.add_argument("wav", type=Path, help="One integer PCM WAV, at most six seconds")
    parser.add_argument("--memory", type=Path, help="Per-language template file, initially absent")
    parser.add_argument("--correct", help="Save this label after printing the recognition result")
    args = parser.parse_args(argv)
    path = args.memory
    if args.correct is not None:
        if path is None:
            parser.error("--correct requires --memory")
        if args.correct not in WORDS[args.lang]:
            parser.error("Expected one of " + ", ".join(WORDS[args.lang]))
    try:
        memory = Templates.restore(path.read_bytes()) if path and path.exists() else Templates()
        samples = acoustic.read_wav(args.wav)
        result = predict(samples, args.lang, memory)
        print(*(f"{k}={v or '-'}" for k, v in result._asdict().items()), flush=True)
        if args.correct is not None:
            updated = memory.correct(samples, args.correct)
            data = memory.dump()
            if updated:
                _save(path, data)
            print(f"updated={int(updated)} bytes={len(data)}")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
