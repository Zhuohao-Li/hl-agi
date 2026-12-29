"""Rank CIFAR-100 classes for one test example or photograph using local voting rules."""

import argparse
from pathlib import Path

import numpy as np

from .data import CACHE, class_names, load
from .demo import read_image
from .runtime import Rules

DEFAULT_MODEL = CACHE / "rules" / "local-test.bin"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--index", type=int, default=0, help="Zero-based test row, 0–9999")
    source.add_argument("--image", type=Path, help="Local picture to center-crop to 32 × 32 RGB")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Local rules .bin file")
    args = parser.parse_args(argv)
    if not 0 <= args.index < 10_000:
        parser.error("--index must be in 0..9999")
    if not args.model.is_file():
        parser.error(
            f"No model at {args.model}. Run python -m experiments.cifar.fit_rules --test "
            "or specify --model PATH"
        )

    try:
        if args.image is None:
            images, labels = load("test")
            image = images[args.index]
        else:
            image = read_image(args.image)
        names = class_names()
        scores = Rules(args.model.read_bytes()).scores(image[None])[0]
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))

    print(f"Top 5 by vote score ({args.model.name})")
    for i in np.argsort(-scores.astype(np.int64), kind="stable")[:5]:
        print(f"{names[i]:20s} {scores[i]:+d}")
    if args.image is None:
        print(f"Test example {args.index}, true class: {names[labels[args.index]]}")


if __name__ == "__main__":
    main()
