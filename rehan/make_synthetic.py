"""Make fake feature files (same format as Baig's) so the pipeline can be built before real data.
Usage: python make_synthetic.py [--out ../data/features] [--n 600]"""
import argparse, os
import numpy as np
from scipy.io import savemat

M, T = 64, 198


def clip(label, rng):
    f = np.arange(M)[:, None]; t = np.arange(T)[None, :]
    base = rng.normal(-6, 0.5, (M, T))
    if label == 0:    # speech: low-freq formant bands, syllabic (~4 Hz) modulation
        env = 0.5 + 0.5 * np.sin(2 * np.pi * rng.uniform(3, 5) * t / 100 + rng.uniform(0, 6))
        for c in rng.uniform(5, 30, 3):
            base += 5 * env * np.exp(-((f - c) ** 2) / 20)
    elif label == 1:  # music: sustained harmonic stripes
        f0 = rng.uniform(4, 10)
        for k in range(1, 6):
            base += 5 / k * np.exp(-((f - k * f0) ** 2) / 2) * (0.8 + 0.2 * np.sin(t / rng.uniform(10, 30)))
    else:             # noise: flat broadband, slight tilt
        base += rng.uniform(1, 3) - rng.uniform(0, 0.03) * f
    return (base + rng.normal(0, 0.4, (M, T))).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "data", "features"))
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    os.makedirs(a.out, exist_ok=True)
    for name, n in [("train", a.n), ("val", a.n // 4), ("test", a.n // 4)]:
        y = (np.arange(n) % 3).astype(np.uint8) + 1
        X = np.stack([clip(int(l) - 1, rng) for l in y], axis=-1)[:, :, None, :]  # 64x198x1xN
        savemat(os.path.join(a.out, f"{name}.mat"), {
            "X": X, "y": y[:, None], "F": rng.normal(size=(n, 45)).astype(np.float32),
            "featNames": np.array([f"f{i}" for i in range(45)], dtype=object),
            "files": np.array([f"synthetic_{name}_{i}.wav" for i in range(n)], dtype=object)})
        print(f"wrote {name}.mat  X={X.shape}")


if __name__ == "__main__":
    main()
