"""Procedural stand-in audio generators for the SNS project.

Used two places:
  1. build_features_py.py - when the OneDrive data/clips folder has not been
     synced yet, so the pipeline (and Rehan's training) can run on
     "close enough" data (same spirit as rehan/make_synthetic.py).
  2. make_demo_samples.py - demo/samples/*.wav (2 per class) for Shammas.

These are NOT the real datasets (UrbanSound8K / GTZAN / LibriSpeech);
they are only stand-ins and are labelled as such in the report.
"""
import numpy as np

FS = 16000
N = 32000  # 2 s


def speech(r: np.random.Generator) -> np.ndarray:
    """Voiced-speech-like: gliding f0 in 100-260 Hz, syllable-rate AM
    (~3-5 Hz), formant envelope, occasional fricative bursts."""
    t = np.arange(N) / FS
    # f0 contour: glides between 120 and 240 Hz (Hz, then to cycles/sample)
    n_g = 4
    centers = np.linspace(0.1, 0.9, n_g + 2)
    heights = r.uniform(120, 240, n_g + 2)
    f0_hz = np.interp(t, centers, heights)
    f0 = f0_hz / FS                                   # cycles per sample
    phase = 2 * np.pi * np.cumsum(f0)
    # glottal-like pulse train (harmonics with 1/k amplitude, 1/k**0.8 decay
    # is a decent single-source approximation)
    x = np.zeros(N)
    for k in range(1, 18):
        x += np.sin(phase * k + r.uniform(0, 6)) / k ** 1.3
    # syllable-rate amplitude modulation
    rate = r.uniform(3.0, 5.0)
    env = (0.55 + 0.45 * np.sin(2 * np.pi * rate * t + r.uniform(0, 6))) ** 2
    x = x * env
    # a few fricative bursts (high-frequency noise, 20-50 ms)
    for _ in range(int(r.integers(2, 5))):
        st = int(r.integers(0, N - 1500))
        burst = r.standard_normal(1500) * np.hanning(1500)
        W = np.fft.rfft(burst)
        W[(np.fft.rfftfreq(1500, 1 / FS) < 1500)] *= 0
        burst = np.fft.irfft(W, 1500)
        x[st:st + 1500] += 0.25 * burst * env[st]
    return x


def music(r: np.random.Generator) -> np.ndarray:
    """Music-like: sustained chord tones with stable pitch, note changes
    every 0.25-0.5 s, exponential decay (piano-ish)."""
    x = np.zeros(N)
    scale = [0, 2, 4, 7, 9]                      # minor pentatonic
    pos = 0
    base_hz = r.uniform(110, 330)
    while pos < N:
        L = int(r.uniform(0.25, 0.5) * FS)
        root = base_hz * 2 ** (r.choice(scale) / 12)
        chord = [root, root * 2 ** (r.choice(scale + [12]) / 12)]
        n_inst = int(r.integers(1, 3))
        segL = min(L, N - pos)
        seg = np.arange(segL) / FS
        inst = np.zeros(segL)
        for _ in range(n_inst):
            h = int(r.integers(1, 6))
            inst += np.sin(2 * np.pi * chord[0] * h * seg + r.uniform(0, 6)) / h
        # gentle attack + exponential decay
        a = min(30, segL // 10)
        env = np.ones(segL)
        env[:a] = np.linspace(0, 1, a)
        env *= np.exp(-3 * np.arange(segL) / segL)
        x[pos:pos + segL] += 0.4 * inst * env
        pos += L
        if r.random() < 0.4:
            base_hz = r.uniform(110, 330)
    return x


def noise(r: np.random.Generator) -> np.ndarray:
    """Noise-like: white / pink / band-limited, with slow random envelopes
    (air-conditioner hum, jackhammer rumble, siren sweep)."""
    w = r.standard_normal(N)
    kind = int(r.integers(0, 4))
    f = np.fft.rfftfreq(N, 1 / FS)
    if kind == 0:          # white
        x = w
    elif kind == 1:       # pink-ish (1/f)
        W = np.fft.rfft(w)
        W /= np.sqrt(np.maximum(np.arange(len(W)), 1))
        x = np.fft.irfft(W, N)
    elif kind == 2:       # band-limited (e.g. 200-3000 Hz rumble)
        W = np.fft.rfft(w)
        lo = r.uniform(100, 2000)
        W[(f < lo) | (f > lo + r.uniform(300, 3000))] = 0
        x = np.fft.irfft(W, N)
    else:                 # siren sweep: chirp + white
        sweep = np.sin(2 * np.pi * (600 + 300 * np.sin(2 * np.pi * 0.4 * np.arange(N) / FS)))
        x = w + 1.5 * sweep
    # slow amplitude envelope (0.2-2 Hz)
    t = np.arange(N) / FS
    env = 0.6 + 0.4 * np.sin(2 * np.pi * r.uniform(0.2, 2.0) * t + r.uniform(0, 6))
    return x * env


GENERATORS = {'speech': speech, 'music': music, 'noise': noise}


def gen_clip(cls: str, r: np.random.Generator) -> np.ndarray:
    x = GENERATORS[cls](r)
    return x / (np.max(np.abs(x)) + 1e-9)
