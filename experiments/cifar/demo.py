"""Rank CIFAR-100 categories for a development example or one local picture."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .data import CACHE, class_names, development_mask, load
from .policy import FEATURES, scores


def read_image(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        rgb = ImageOps.exif_transpose(image).convert("RGB")
        square = ImageOps.fit(rgb, (32, 32), Image.Resampling.LANCZOS)
        return np.asarray(square).transpose(2, 0, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--image", type=Path)
    source.add_argument("--index", type=int, default=0, help="Development index, 0–4999")
    parser.add_argument("--variant", choices=FEATURES, default="color")
    args = parser.parse_args()
    if not 0 <= args.index < 5000:
        parser.error("--index must be in 0..4999")
    path = CACHE / f"{args.variant}-dev.npy"
    if not path.exists():
        parser.error(f"First run python -m experiments.cifar.train {args.variant}")
    weights = np.load(path, allow_pickle=False)
    names = class_names()
    if args.image:
        image = read_image(args.image)
    else:
        images, labels = load("train")
        position = np.flatnonzero(development_mask(labels))[args.index]
        image = images[position]
        print(f"Development example {args.index}, true class: {names[labels[position]]}")
    values = scores(image[None], weights, args.variant)[0]
    print("Top 5 by ridge score (not probabilities)")
    for index in np.argsort(-values, kind="stable")[:5]:
        print(f"{names[index]:20s} {values[index]:+.5f}")


if __name__ == "__main__":
    main()
