"""Small-vocabulary acoustic front end. Each 15 ms step costs 13 signed bytes."""

import wave
from pathlib import Path

import numpy as np

RATE = 8000
WINDOW = 240  # 30 ms
HOP = 120
FFT = 256
BANDS = 24


def read_wav(path: str | Path) -> np.ndarray:
    """Decode integer PCM, mix channels and return mono float32 at 8 kHz."""
    try:
        with wave.open(str(path), "rb") as wav:
            channels, width, rate, frames, *_ = wav.getparams()
            raw = wav.readframes(frames)
    except (EOFError, wave.Error) as exc:
        raise ValueError("Expected an integer PCM WAV file") from exc
    if not frames or len(raw) != frames * width * channels or not rate:
        raise ValueError("Empty or incomplete WAV")
    if width == 1:
        pcm = np.frombuffer(raw, np.uint8).astype(np.float32) - 128
    elif width == 3:
        octets = np.frombuffer(raw, np.uint8).reshape(-1, 3).astype(np.int32)
        unsigned = octets[:, 0] | (octets[:, 1] << 8) | (octets[:, 2] << 16)
        pcm = (unsigned ^ (1 << 23)) - (1 << 23)
    else:
        pcm = np.frombuffer(raw, dtype=f"<i{width}")
    mono = pcm.reshape(-1, channels).mean(axis=1, dtype=np.float64) / (1 << (8 * width - 1))
    if rate > RATE:
        # Windowed-sinc low pass before decimation. The cutoff leaves room below 4 kHz.
        radius = int(np.ceil(8 * rate / RATE))
        kernel = np.sinc(0.92 * RATE / rate * np.arange(-radius, radius + 1))
        kernel *= np.hamming(len(kernel))
        mono = np.convolve(np.pad(mono, radius, mode="edge"), kernel / kernel.sum(), mode="valid")
    if rate != RATE:
        times = np.arange(round(len(mono) * RATE / rate)) * rate / RATE
        mono = np.interp(times, np.arange(len(mono)), mono)
    return mono.clip(-1, 1).astype(np.float32)


def _filterbank():
    # Triangles have equally spaced centers on the mel scale.
    edges = 700 * np.expm1(np.linspace(np.log1p(60 / 700), np.log1p(3900 / 700), BANDS + 2))
    hz = np.fft.rfftfreq(FFT, 1 / RATE)[:, None]
    slope = (hz - edges[:-1]) / np.diff(edges)
    return np.maximum(0, np.minimum(slope[:, :-1], 1 - slope[:, 1:]))


_MEL = _filterbank()
_DCT = np.cos((np.arange(BANDS)[:, None] + 0.5) * np.arange(1, 11) * np.pi / BANDS)
_DCT *= np.sqrt(2 / BANDS)


def _trim(samples):
    # Variance rejects a constant microphone offset. Keep gaps *inside* the utterance.
    blocks = np.lib.stride_tricks.sliding_window_view(samples, 80)[::40]
    power = blocks.var(axis=1)
    active = np.flatnonzero(power > max(1e-10, 0.001 * power.max()))
    if len(active) < 4:
        raise ValueError("Silent or too short for speech features")
    signal = samples[40 * active[0] : 40 * active[-1] + 80]
    if len(signal) < WINDOW + HOP:
        raise ValueError("Too little active audio")
    signal = signal - signal.mean()
    return signal / np.max(np.abs(signal))


def _pitch(frames):
    """Relative pitch preserves tonal movement while ignoring the speaker's register."""
    centered = frames - frames.mean(axis=1, keepdims=True)
    spectrum = np.fft.rfft(centered, 2 * FFT)
    corr = np.fft.irfft(np.abs(spectrum) ** 2)
    energy = np.pad(np.cumsum(centered**2, axis=1), ((0, 0), (1, 0)))
    lag = np.arange(19, 102)  # 80–400 Hz, plus a neighbor on each side
    overlap = energy[:, -1:] - energy[:, lag]
    score = corr[:, lag] / np.sqrt(energy[:, WINDOW - lag] * overlap + 1e-12)
    peaks = (score[:, 1:-1] > score[:, :-2]) & (score[:, 1:-1] >= score[:, 2:])
    quality = np.where(peaks, score[:, 1:-1], 0)
    voiced = quality.max(axis=1) > 0.5
    # Prefer the fundamental period to longer multiples when the peaks nearly tie.
    period = lag[1:-1][np.argmax(quality - 0.001 * lag[1:-1], axis=1)]
    pitch = np.zeros(len(frames))
    if voiced.any():
        pitch[voiced] = np.log2(np.median(period[voiced]) / period[voiced])
    return pitch.clip(-1, 1)


def features(samples: np.ndarray) -> np.ndarray:
    """Return (frames, 13) int8: ten MFCCs, log energy, its slope and relative pitch."""
    samples = np.asarray(samples, dtype=np.float64)
    if samples.ndim != 1 or samples.size < WINDOW + HOP or not np.isfinite(samples).all():
        raise ValueError("Expected a finite mono signal at least 45 ms long")
    signal = _trim(samples)
    signal = np.pad(signal, (0, (WINDOW - len(signal)) % HOP))
    frames = np.lib.stride_tricks.sliding_window_view(signal, WINDOW)[::HOP]
    energy = np.log(np.mean(frames**2, axis=1) + 1e-6)
    emphasized = signal.copy()
    emphasized[1:] -= 0.95 * signal[:-1]
    windows = np.lib.stride_tricks.sliding_window_view(emphasized, WINDOW)[::HOP]
    power = np.abs(np.fft.rfft(windows * np.hamming(WINDOW), FFT)) ** 2
    cepstra = np.dot(np.log(np.dot(power, _MEL) + 1e-6), _DCT)
    # Retain part of a stationary vowel's spectrum. Full mean removal erases it.
    cepstra -= 0.6 * cepstra.mean(axis=0)
    cepstra /= np.sqrt(cepstra.var(axis=0) + 2.0)
    tracks = np.column_stack(
        (cepstra, (energy - energy.mean()) / 3, np.gradient(energy) / 2, _pitch(frames))
    )
    return np.rint(20 * tracks).clip(-127, 127).astype(np.int8)
