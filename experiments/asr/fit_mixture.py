"""Refine each phone state by splitting its Gaussian and realigning the speech."""

import argparse

import numpy as np

from .fit_speech import training_data
from .mixture import Mixture
from .speech import CACHE, Speech


def refine(base, examples):
    """Only the initial state and exported checkpoints use quantized parameters."""
    if not examples:
        raise ValueError("Missing aligned training speech")
    x = np.vstack([a for a, _ in examples])
    model = Mixture.from_single(base)
    for rounds in ((7, 2, 2), (6, 2, 2), (6, 2)):
        for i, steps in enumerate(rounds):
            model = model.fit(x, model.labels(examples), split=i == 0, steps=steps)
        yield model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lang", choices=("zh", "en"))
    lang = parser.parse_args().lang
    if lang == "en":
        from .libri_train import records

        seed = CACHE / "en-plus-8.hls"
    else:
        from .aishell_train import records

        seed = CACHE / "zh-8.hls"

    base = Speech.load(seed.read_bytes())
    data = records()
    train = [r for r in data if r[2] != data[-1][2]]
    phones, entries, examples = training_data(train, lang, supplement=lang == "en")
    if base.lang != lang or len(base.phones) != len(phones) or entries != base.entries:
        raise ValueError("Rebuild the seed on the same training split")
    print(f"{len(examples)}/{len(train)} training utterances", flush=True)
    for mixture in refine(base, examples):
        path = CACHE / f"{lang}-mix-{mixture.k}.hls"
        model = Speech(lang, phones, entries, mixture=mixture)
        path.write_bytes(model.dump())
        print(path.name, path.stat().st_size, flush=True)


if __name__ == "__main__":
    main()
