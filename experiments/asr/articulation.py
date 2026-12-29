"""Frame-level speech measurements at 8 kHz. No dictionary or fitted parameters."""

import numpy as np

RATE = 8000
HOP = 80
FFT = 512
HZ = np.fft.rfftfreq(FFT, 1 / RATE)


def _pitch(frames):
    """Look for the first strong repetition in a 40 ms window."""
    x = frames - frames.mean(1, keepdims=True)
    # The longest lag is 124 samples. Zero padding to 512 avoids circular overlap.
    corr = np.fft.irfft(abs(np.fft.rfft(x, FFT)) ** 2)
    energy = np.pad(np.cumsum(x * x, axis=1), ((0, 0), (1, 0)))
    lag = np.arange(16, 125)
    left = energy[:, x.shape[1] - lag]
    right = energy[:, -1:] - energy[:, lag]
    similarity = corr[:, lag] / np.sqrt(left * right + 1e-30)
    a, b, c = similarity[:, :-2], similarity[:, 1:-1], similarity[:, 2:]
    peaks = (b > a) & (b >= c)
    # Interpolate between sampled lags. Prefer the fundamental to its multiples.
    shift = np.clip((c - a) / (2 * np.maximum(2 * b - a - c, 1e-12)), -0.5, 0.5)
    strength = np.where(peaks, b + (c - a) * shift / 4, 0).clip(0, 1)
    first = np.argmax(strength >= strength.max(1, keepdims=True) - 0.04, axis=1)
    index = np.arange(len(x)), first
    return strength[index], RATE / (lag[1:-1][first] + shift[index])


def _formants(power, f0):
    """Suppress individual harmonics, then locate two separated envelope peaks."""
    # First difference with slight leakage compensates the glottal spectral tilt.
    tilted = power * (1 + 0.96**2 - 1.92 * np.cos(2 * np.pi * HZ / RATE))
    # Gaussian frequency smoothing, widened for widely spaced harmonics.
    width = np.maximum(85, 0.5 * f0)
    time = np.fft.fftfreq(FFT, RATE / FFT)  # circular lags in seconds
    kernel = np.exp(-2 * np.pi**2 * (width[:, None] * time) ** 2)
    envelope = np.fft.rfft(np.fft.irfft(tilted) * kernel).real
    peaks = (envelope > np.roll(envelope, 1, 1)) & (envelope >= np.roll(envelope, -1, 1))
    peaks &= envelope > 0.01 * envelope.max(1, keepdims=True)
    peaks &= f0[:, None] > 0

    def first(mask):
        return HZ[np.argmax(peaks & mask, axis=1)]  # zero when there is no peak

    f1 = first((HZ >= 180) & (HZ <= 1050))
    f2 = first((HZ >= 650) & (HZ <= 3400) & (HZ >= f1[:, None] + 300))
    return f1, f2


def measure(samples: np.ndarray) -> dict[str, np.ndarray]:
    """Return one observation per 10 ms, centered at sample 80*i, including pauses.

    Input is normalized mono PCM. Frequencies are in Hz. Report f0 and the
    first two resonances only if voicing reaches 0.5. Zero means unavailable.
    db is relative to the 95th percentile of frames within 50 dB of the peak.
    high and nasal are power fractions above 2.5 kHz and in 200–400 Hz.
    voicing measures periodicity, zcr sign changes and flux the Hellinger
    distance between successive power distributions.
    """
    x = np.asarray(samples, dtype=float)
    if x.ndim != 1 or not x.size or not np.isfinite(x).all():
        raise ValueError("Expected nonempty finite mono audio")
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(x, 160, "reflect"), 321)[::HOP]
    short = frames[:, 60:-60]  # 25 ms, centered at the same sample
    centered = short - short.mean(1, keepdims=True)
    power = abs(np.fft.rfft(centered * np.hanning(201), FFT)) ** 2
    power[:, 0] = 0
    total = power.sum(1)
    total[total < 1e-20] = 0
    reference = np.percentile(total[total > total.max() * 1e-5], 95) if total.max() else 1
    db = 10 * np.log10(np.maximum(total / reference, 1e-8))
    active = db > -60
    spectrum = power / np.maximum(total[:, None], 1e-30)
    spectrum[~active] = 0
    high = spectrum[:, HZ >= 2500].sum(1)
    nasal = spectrum[:, (HZ >= 200) & (HZ <= 400)].sum(1)
    zcr = np.mean(np.diff(np.signbit(centered), axis=1), axis=1)
    zcr[~active] = 0
    change = np.diff(np.sqrt(spectrum), axis=0)
    flux = np.r_[0, np.sqrt(0.5 * np.sum(change * change, axis=1))]
    voicing, f0 = _pitch(frames)
    # A high-frequency whistle can also be periodic.
    voicing[spectrum[:, HZ < 1200].sum(1) < 0.05] = 0
    f0[voicing < 0.5] = 0
    f1, f2 = _formants(spectrum, f0)
    return {
        "db": db,
        "voicing": voicing,
        "f0": f0,
        "f1": f1,
        "f2": f2,
        "centroid": np.dot(spectrum, HZ),
        "high": high.clip(0, 1),
        "nasal": nasal.clip(0, 1),
        "zcr": zcr,
        "flux": flux.clip(0, 1),
    }
