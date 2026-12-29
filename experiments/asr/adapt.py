"""Score a held training speaker online, then adapt Gaussian means from corrections."""

import argparse

import numpy as np

from .export_voice import compile_voice
from .fit_speech import state_path
from .fourbit import pack, unpack
from .language import Lexicon, fit_pairs
from .mixture import Mixture
from .pronounce import lexicon
from .speech import CACHE, Speech, edits, frames, read_wav, tokens


class Corrections:
    """Convert user feedback to a state path without changing the recognition vocabulary."""

    def __init__(self, model, use_dictionary=False):
        self.lang = model.lang
        self.table = {
            entry[0]: path for entry, path in zip(model.entries, model.words, strict=True)
        }
        self.phones = {}
        if use_dictionary:
            # The model stores numeric phone IDs. Recover their names solely
            # from the existing training vocabulary and pronunciation dictionary.
            known = lexicon(list(self.table), self.lang)
            for word, ids, _ in model.entries:
                for phone, i in zip(known[word], ids, strict=True):
                    if self.phones.setdefault(phone, i) != i:
                        raise ValueError("Pronunciation and model phone inventories differ")

    def path(self, words):
        if not words:
            return None
        missing = set(words).difference(self.table)
        if self.phones and missing:
            for word, phones in lexicon(sorted(missing), self.lang).items():
                if all(p in self.phones for p in phones):
                    self.table[word] = tuple(
                        3 * self.phones[p] + j for p in phones for j in (1, 2, 3)
                    )
        if any(word not in self.table for word in words):
            return None
        return state_path(words, self.table)


class Adapter:
    """One speaker's online MAP estimate, initialized with 16 prior frames per Gaussian."""

    def __init__(self, background: Mixture):
        self.model = background
        self.mass = np.full_like(background.weight, 16)

    def update(self, x, path) -> bool:
        """Adapt after scoring. Skip corrections with missing phones or too few frames."""
        if path is None or not 0 < np.count_nonzero(path) <= len(x):
            return False
        m = self.model
        x = np.asarray(x, dtype=np.float32)
        states = m.labels([(x, path)])
        # Viterbi selects the state. Use posterior weights over its Gaussian components.
        xx = np.column_stack((x * x, x))
        cost = np.einsum("td,ktd->kt", xx, m.linear[:, states]) + m.offset[:, states]
        post = np.exp(cost.min(axis=0) - cost)
        post /= post.sum(axis=0)
        means = m.mean.copy()
        mass = self.mass.copy()
        for k, p in enumerate(post):
            counts = np.bincount(states, weights=p, minlength=m.s).astype("f")
            sums = np.zeros_like(means[k])
            np.add.at(sums, states, p[:, None] * x)
            mass[k] += counts
            # Prior observations are already represented in the current mean.
            means[k] += (sums - counts[:, None] * means[k]) / mass[k, :, None]
        self.model = Mixture(means, m.variance, m.weight)
        self.mass = mass
        return True


def prequential(model, held, decoder, corrections):
    """Predict each held utterance twice before revealing its transcript to the adapter."""
    background = unpack(pack(model.emissions))
    adapter = Adapter(background)
    before = after = length = updated = 0
    for path, text, *_ in held:
        x = frames(read_wav(path), background)
        baseline = decoder.predict(background(x))
        personalized = decoder.predict(adapter.model(x))
        words = tokens(text, model.lang)
        before += edits(words, baseline)
        after += edits(words, personalized)
        length += len(words)
        updated += adapter.update(x, corrections.path(words))
    return adapter, before, after, length, updated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lang", choices=("zh", "en"))
    lang = parser.parse_args().lang
    if lang == "zh":
        from .aishell_train import records
    else:
        from .libri_train import records

    model = Speech.load((CACHE / f"{lang}-mix-4.hls").read_bytes())
    rows = records()
    speaker = rows[-1][2]
    held = [r for r in rows if r[2] == speaker][:12]
    pairs = None
    if lang == "en":
        train = (tokens(text, lang) for _, text, talker, _ in rows if talker != speaker)
        pairs = fit_pairs(model.entries, train)
    decoder = Lexicon(model, pairs)
    corrections = Corrections(model, use_dictionary=True)
    adapter, before, after, length, updated = prequential(model, held, decoder, corrections)
    print(f"{lang} speaker {speaker}, {updated}/{len(held)} corrections aligned")
    print(
        f"frozen {before}/{length} ({before / length:.2%}), online {after}/{length} ({after / length:.2%})"
    )
    print(f"background voice {len(compile_voice(model, pairs))} bytes")
    print(f"session means and counts {adapter.model.mean.nbytes + adapter.mass.nbytes} bytes")


if __name__ == "__main__":
    main()
