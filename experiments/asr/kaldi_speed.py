"""Change speed on original training audio only. No extra speakers or unique speech."""

import argparse
import hashlib
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import kaldi_data, kaldi_recipe, kaldi_refresh
from .kaldi_setup import BASE


def resample(samples, step):
    """Resample by 10 / step with ten windowed-sinc phases and a low-pass cutoff."""
    if step not in (9, 11) or samples.ndim != 1 or len(samples) == 0:
        raise ValueError("Expected mono audio and speed 9 or 11 tenths")
    radius = 24
    cutoff = min(1, 10 / step) * 0.96
    idx = np.arange(-radius, radius + 1)
    padded = np.pad(samples.astype(np.float32), radius)
    frames = np.lib.stride_tricks.sliding_window_view(padded, len(idx))
    output = np.empty((len(samples) * 10 + step - 1) // step, dtype=np.float32)
    for phase in range(10):
        start, fraction = divmod(phase * step, 10)
        t = idx - fraction / 10
        kernel = np.sinc(cutoff * t) * np.sinc(t / radius)
        kernel[np.abs(t) >= radius] = 0
        dest = output[phase::10]
        dest[:] = np.einsum(
            "ij,j->i", frames[start::step][: len(dest)], (kernel / kernel.sum()).astype(np.float32)
        )
    return np.rint(output).clip(-32768, 32767).astype("<i2")


def augment(root, records, nj):
    folder = root / "wav"
    folder.mkdir(exist_ok=True)

    def change(record):
        path, text, speaker, key = record
        with wave.open(str(path), "rb") as src:
            if src.getparams()[:3] != (1, 2, 16000):
                raise ValueError(f"Expected mono PCM16 16 kHz audio: {path}")
            signal = np.frombuffer(src.readframes(src.getnframes()), dtype="<i2")
        rows = [record]
        for step in (9, 11):
            prefix = f"sp{step}-"
            out = folder / f"{prefix}{key}.wav"
            with wave.open(str(out), "wb") as dst:
                dst.setparams((1, 2, 16000, 0, "NONE", ""))
                dst.writeframes(resample(signal, step).tobytes())
            rows.append((out, text, prefix + speaker, prefix + key))
        return rows

    with ThreadPoolExecutor(max_workers=nj) as workers:
        return [r for group in workers.map(change, records) for r in group]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lang", choices=("zh", "en"))
    parser.add_argument("--nj", type=int, default=6)
    parser.add_argument("--base", type=Path, default=BASE)
    args = parser.parse_args()
    root = kaldi_refresh.workspace(args.base.resolve(), args.lang, "speed")
    rows = augment(root, kaldi_data._rows(args.lang, "train"), args.nj)
    print(kaldi_data.write_rows(args.lang, root, "train", rows), flush=True)

    (root / "train.sha256").write_text(
        hashlib.sha256((root / "data/train/text").read_bytes()).hexdigest() + "\n"
    )
    kaldi_recipe.features(root, args.lang, "train", args.nj)
    kaldi_refresh.align(root, args.nj)
    kaldi_refresh.fit(root)


if __name__ == "__main__":
    main()
