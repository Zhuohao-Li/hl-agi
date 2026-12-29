"""Recount development transitions and the frozen classifier's test accuracy."""

import csv
import sys

import numpy as np

from .data import CACHE, class_names, development_mask, load


def counts(truth, prediction, previous):
    if truth.shape != prediction.shape or prediction.shape != previous.shape:
        raise ValueError("Cannot compare predictions with different sample counts")
    correct = prediction == truth
    before = previous == truth
    return tuple(
        np.bincount(truth[mask], minlength=100)
        for mask in (correct, ~before & correct, before & ~correct)
    )


def saved(name):
    return np.load(CACHE / f"{name}-predictions.npy", allow_pickle=False)


def main():
    _, labels = load("train")
    dev = labels[development_mask(labels)]
    columns = {}
    previous = saved("color-dev")
    columns["color"] = counts(dev, previous, previous)[0]
    for variant in ("edges", "palette", "texture"):
        current = saved(f"{variant}-dev")
        hits, wins, losses = counts(dev, current, previous)
        columns[variant] = hits
        columns[f"{variant}_fixed"] = wins
        columns[f"{variant}_lost"] = losses
        previous = current
    _, test = load("test")
    final = saved("texture-test")
    columns["texture_test"] = counts(test, final, final)[0]

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["class", *columns])
    for name, *values in zip(class_names(), *columns.values(), strict=True):
        writer.writerow([name, *values])
    writer.writerow(["total", *(col.sum() for col in columns.values())])


if __name__ == "__main__":
    main()
