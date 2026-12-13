"""make_channel_trainset.py - build data/features/train_channel.mat (Shammas)."""
import os, sys, argparse, wave
import numpy as np
from scipy.io import loadmat, savemat

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(ROOT, 'baig', 'py'))
sys.path.insert(0, os.path.join(ROOT, 'shammas'))
import sns_baig
from apply_channel import apply_channel
import logmel_fit as lm

ap = argparse.ArgumentParser()
ap.add_argument('--reps', type=int, default=2)
ap.add_argument('--seed', type=int, default=1)
a = ap.parse_args()
rng = np.random.default_rng(a.seed)

d = loadmat(os.path.join(ROOT, 'data', 'features', 'train.mat'))
files = [str(np.ravel(f)[0]) for f in d['files'].ravel()]
y = d['y'].ravel()
idx = [i for i, f in enumerate(files) if not f.endswith('_aug')]

def load(rel):
    path = os.path.join(ROOT, 'data', 'clips', rel)
    if not os.path.exists(path):
        return None
    with wave.open(path, 'rb') as w:
        sr = w.getframerate()
        raw = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    return sns_baig.preprocess(raw.astype(np.float64) / 32768.0, sr)   # same as build_features.py

# sanity check on the first 5 existing clips
diffs = []
for i in idx:
    x = load(files[i])
    if x is None: continue
    diffs.append(np.abs(lm.extract_logmel(x) - d['X'][:, :, 0, i]).max())
    if len(diffs) == 5: break
print('CHECK max |mine - stored| per clip:', np.round(diffs, 5), '(want ~0)')

Xs, ys, fs, missing = [], [], [], 0
for n, i in enumerate(idx):
    x = load(files[i])
    if x is None:
        missing += 1; continue
    for r in range(a.reps):
        model = str(rng.choice(['awgn', 'rayleigh', 'nakagami']))
        snr = rng.uniform(0, 20)
        p = {'m': rng.uniform(0.5, 4.0), 'blockLen': 320}
        xc = apply_channel(x, model, snr, p, rng)
        Xs.append(lm.extract_logmel(xc))
        ys.append(y[i]); fs.append(files[i] + f'_ch{r}')
    if n % 300 == 0:
        print(f'  {n}/{len(idx)}')

print(f'skipped {missing} clips missing on disk')
X = np.stack(Xs, axis=-1)[:, :, None, :].astype(np.float32)
filesCell = np.empty((len(fs), 1), dtype=object)
filesCell[:, 0] = [np.array(f, dtype='U') for f in fs]
out = os.path.join(ROOT, 'data', 'features', 'train_channel.mat')
savemat(out, {'X': X, 'y': np.array(ys, dtype=np.uint8).reshape(-1, 1), 'files': filesCell},
        do_compression=False)
print('saved', out, X.shape, 'class counts', np.bincount(np.array(ys)))