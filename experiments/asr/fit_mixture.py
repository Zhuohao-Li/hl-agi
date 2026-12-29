"""Refine each phone state by splitting its Gaussian and realigning the speech."""

import argparse

import numpy as np

from .fit_speech import training_data
from .mixture import Mixture
from .speech import CACHE, Speech


def refine(base, examples, *, extend=False):
    """Only the initial state and exported checkpoints use quantized parameters."""
    if not examples:
        raise ValueError("Missing aligned training speech")
    x = np.vstack([a for a, _ in examples])
    if extend:
        model = base.emissions
        if not isinstance(model, Mixture) or model.k != 8:
            raise ValueError("Extension requires an eight-component mixture")
        # Realign once at the restored resolution before the first split.
        model = model.fit(x, model.labels(examples), steps=2)
        schedule = ((6, 2, 2), (6, 2, 2))
    else:
        model = Mixture.from_single(base)
        schedule = ((7, 2, 2), (6, 2, 2), (6, 2))
    for rounds in schedule:
        for i, steps in enumerate(rounds):
            model = model.fit(x, model.labels(examples), split=i == 0, steps=steps)
        yield model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lang", choices=("zh", "en"))
    parser.add_argument(
        "--extend",
        action="store_true",
        help="Start with the saved eight-component mixture and fit 16 and 32 components",
    )
    args = parser.parse_args()
    lang = args.lang
    if lang == "en":
        from .libri_train import records

        seed = CACHE / "en-plus-8.hls"
    else:
        from .aishell_train import records

        seed = CACHE / "zh-8.hls"

    if args.extend:
        seed = CACHE / f"{lang}-mix-8.hls"
    base = Speech.load(seed.read_bytes())
    data = records()
    train = [r for r in data if r[2] != data[-1][2]]
    phones, entries, examples = training_data(train, lang, supplement=lang == "en")
    if base.lang != lang or len(base.phones) != len(phones) or entries != base.entries:
        raise ValueError("Rebuild the seed on the same training split")
    print(f"{len(examples)}/{len(train)} training utterances", flush=True)
    for mixture in refine(base, examples, extend=args.extend):
        path = CACHE / f"{lang}-mix-{mixture.k}.hls"
        model = Speech(lang, phones, entries, mixture=mixture)
        path.write_bytes(model.dump())
        print(path.name, path.stat().st_size, flush=True)


if __name__ == "__main__":
    main()
