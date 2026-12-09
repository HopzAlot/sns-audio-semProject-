"""Synthetic stand-in feature files (same format as Baig's). Throwaway data.
Usage: python rehan/make_synthetic.py [--per-class 300] [--out data/features]"""
import argparse, os
import numpy as np, librosa
from scipy.io import savemat

FS, N = 16000, 32000
t = np.arange(N) / FS


def speech(r):
    f0 = np.cumsum(r.uniform(100, 220) * (1 + 0.15 * np.sin(2 * np.pi * r.uniform(0.5, 2) * t + r.uniform(0, 6)))) / FS
    x = sum(np.sin(2 * np.pi * k * f0) / k for k in range(1, 15))
    return x * (0.55 + 0.45 * np.sin(2 * np.pi * r.uniform(3.5, 4.5) * t + r.uniform(0, 6))) ** 2


def music(r):
    x = np.zeros(N)
    pos = 0
    while pos < N:
        L = int(r.uniform(0.25, 0.5) * FS); seg = np.arange(min(L, N - pos)) / FS
        root = r.uniform(110, 440)
        for ratio in r.choice([1, 1.25, 1.5, 2, 2.5], 3, replace=False):
            for h in range(1, 5):
                x[pos:pos + len(seg)] += np.sin(2 * np.pi * root * ratio * h * seg) / h
        x[pos:pos + len(seg)] *= np.exp(-2 * seg)
        pos += L
    return x


def noise(r):
    w = r.normal(size=N); kind = r.integers(3)
    if kind == 1:   # pink-ish
        W = np.fft.rfft(w); W /= np.sqrt(np.maximum(np.arange(len(W)), 1)); w = np.fft.irfft(W, N)
    elif kind == 2:  # band-limited
        W = np.fft.rfft(w); lo = r.uniform(200, 3000); f = np.fft.rfftfreq(N, 1 / FS)
        W[(f < lo) | (f > lo + r.uniform(500, 3000))] = 0; w = np.fft.irfft(W, N)
    return w * (0.6 + 0.4 * np.sin(2 * np.pi * r.uniform(0.2, 2) * t + r.uniform(0, 6)))


def logmel(x):
    x = x / (np.abs(x).max() + 1e-9)
    S = librosa.feature.melspectrogram(y=x.astype(np.float32), sr=FS, n_fft=512, win_length=400,
                                       hop_length=160, window='hamming', n_mels=64, center=False, power=2.0)
    S = np.log(S + 1e-6)
    out = np.full((64, 198), np.log(1e-6), np.float32)
    out[:, :min(198, S.shape[1])] = S[:, :198]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--per-class', type=int, default=300)
    ap.add_argument('--out', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'features'))
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    r = np.random.default_rng(a.seed); os.makedirs(a.out, exist_ok=True)
    gens = [speech, music, noise]
    for name, n in [('train', a.per_class), ('val', a.per_class // 4), ('test', a.per_class // 4)]:
        y = np.repeat([1, 2, 3], n).astype(np.uint8); r.shuffle(y)
        X = np.stack([logmel(gens[l - 1](r)) for l in y], axis=-1)[:, :, None, :].astype(np.float32)
        savemat(os.path.join(a.out, f'{name}.mat'), {
            'X': X, 'y': y[:, None], 'F': r.normal(size=(len(y), 45)),
            'featNames': np.array([f'f{i}' for i in range(45)], dtype=object),
            'files': np.array([f'synthetic_{name}_{i}.wav' for i in range(len(y))], dtype=object)}, format='5')
        print(f'{name}.mat  X={X.shape}')


if __name__ == '__main__':
    main()
