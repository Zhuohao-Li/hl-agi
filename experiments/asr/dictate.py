"""Continuous non-neural dictation with optional corrections after prediction."""

import argparse
from pathlib import Path

from . import balance, homophones, lattice, listen, ngram, recency, robust_costs, variants
from .feedback import Feedback
from .rescore import rescore
from .speech import CACHE, tokens
from .tone_voice import ToneVoice


def prepare(lang):
    """Estimate spelling and word history from training texts. Never open test audio."""
    (CACHE / f"{lang}.ng").write_bytes(ngram.fit(lang).dump())
    if lang == "zh":
        from .pinyin_rules import entries

        blob = homophones.fit()
        (CACHE / "zh.groups").write_bytes(blob)
        (CACHE / "zh.index").write_bytes(homophones.tone_index(blob, entries()))


class Dictation:
    """Keep the acoustic model fixed. A caller can supply a private recent history."""

    def __init__(self, lang, directory=CACHE, *, voice=None, arpa=False, adapt=False):
        if lang not in ("zh", "en"):
            raise ValueError("Expected zh or en")
        self.lang = lang
        self.adapt = adapt
        self.voice = listen.load((voice or directory / f"{lang}-wide.hlc").read_bytes())
        self.lm = ngram.Ngram.load((directory / f"{lang}.ng").read_bytes())
        if self.voice[0] != lang or self.lm.lang != lang:
            raise ValueError("Wrong language in speech files")
        if arpa:
            if lang != "en":
                raise ValueError("LibriSpeech ARPA requires English")
            from .arpa import Associations, Combined, source

            if arpa == "source":
                table = source(self.voice[2])
            else:
                path = directory / "en.arpa-bonus" if arpa is True else Path(arpa)
                table = Associations(path.read_bytes(), self.voice[2])
            self.lm = Combined(self.lm, table)
        self.tone = None
        self.base = self.voice
        if lang == "zh":
            marks = ToneVoice.load(self.voice, (directory / "zh-wide.tones").read_bytes())
            self.base, tones = homophones.expand(
                self.voice,
                self.lm,
                (directory / "zh.groups").read_bytes(),
                (directory / "zh.index").read_bytes(),
            )
            self.tone = marks.extend(self.base, tones)
        self.frozen = self._dictionary(None)

    def _dictionary(self, notes):
        model = self.base if notes is None else recency.adapt(self.base, notes)
        if self.lang == "en":
            model = variants.build(model)
        _, _, labels, words, original = model
        if self.tone:
            # New personal phrases can be used before tone annotation. Their
            # unshifted states receive only the original spectral evidence.
            words = self.tone.words + words[len(self.tone.words) :]
        prices = balance.penalties(self.lang, labels, original)
        return words, prices, [tuple(label.split()) for label in labels]

    def observe(self, samples):
        if self.adapt:
            from .feature_adapt import estimate

            cost, _ = estimate(self.voice, samples)
        else:
            cost = robust_costs.costs(self.voice, samples)
        return self.tone.transform(cost, samples)[0] if self.tone else cost

    def decode(self, cost, notes=None):
        if notes is not None and notes.lang != self.lang:
            raise ValueError("Wrong history language")
        words, prices, spellings = (
            self._dictionary(notes) if notes is not None and notes.past else self.frozen
        )
        arcs = lattice.arcs(cost, words, prices, n=16)
        return rescore(arcs, cost[:, 0], spellings, self.lm, weight=6)

    def predict(self, samples, notes=None):
        return self.decode(self.observe(samples), notes)


def run(engine, wav, profile=None, correction=None):
    if correction is not None and (profile is None or not tokens(correction, engine.lang)):
        raise ValueError("Expected a notes path and a nonempty correction")
    notes = Feedback(engine.lang)
    if profile is not None and profile.exists():
        notes = Feedback.restore(profile.read_bytes(), engine.lang)
    result = engine.predict(listen.read_wav(wav), notes)
    print((" " if engine.lang == "en" else "").join(result), flush=True)
    if correction is not None:
        recency.correct(notes, tokens(correction, engine.lang))
        notes.save(profile)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lang", choices=("zh", "en"))
    parser.add_argument("wav", type=Path, nargs="?")
    parser.add_argument(
        "--prepare", action="store_true", help="Build language tables from training texts"
    )
    parser.add_argument(
        "--notes", type=Path, help="A separate private file per speaker and language"
    )
    parser.add_argument("--correct", help="Learn this transcript after printing the prediction")
    parser.add_argument(
        "--voice", type=Path, help="Use a compressed derivative of the same wide voice"
    )
    parser.add_argument(
        "--adapt", action="store_true", help="Estimate a feature transform from a first pass"
    )
    options = parser.add_mutually_exclusive_group()
    options.add_argument(
        "--arpa-source",
        dest="arpa",
        action="store_const",
        const="source",
        help="Score from the original SLR11 three-gram",
    )
    options.add_argument(
        "--arpa-table", dest="arpa", type=Path, help="Custom compact association file"
    )
    options.add_argument(
        "--arpa", action="store_true", help="Also rescore with pruned LibriSpeech word associations"
    )
    args = parser.parse_args()
    if args.prepare:
        if (
            args.wav
            or args.notes
            or args.correct is not None
            or args.voice
            or args.arpa
            or args.adapt
        ):
            parser.error("--prepare takes only a language")
        prepare(args.lang)
        return
    if not args.wav or (args.correct is not None and not args.notes):
        parser.error("Provide a WAV file and use --notes with --correct")
    run(
        Dictation(args.lang, voice=args.voice, arpa=args.arpa, adapt=args.adapt),
        args.wav,
        args.notes,
        args.correct,
    )


if __name__ == "__main__":
    main()
