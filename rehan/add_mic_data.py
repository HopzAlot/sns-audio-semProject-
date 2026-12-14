"""Build train_mic.mat and val_mic.mat from data/own/{speech,music,noise}_train*.wav."""
import glob, os, sys
import numpy as np
from scipy.io import loadmat, savemat

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, d) for d in ('demo', 'rehan', os.path.join('baig', 'py'), 'shammas')]
import sns_baig
from apply_channel import apply_channel
from classify_wav import read
from sns_cnn.config import CLASSES

FEAT = os.path.join(ROOT, 'data', 'features')
REPS = 5   # own clips are few, so each is repeated, plain and through a random channel
rng = np.random.default_rng(0)
train, val = [], []
sets = {}
for label, cls in enumerate(CLASSES, 1):
    fit, held = [], []
    for path in sorted(glob.glob(os.path.join(ROOT, 'data', 'own', f'{cls}_train*.wav'))):
        x, fs = read(path)
        step = 2 * fs
        clips = [x[i:i + step] for i in range(0, len(x) - step + 1, step)]
        clips = [c for c in clips if np.sqrt(np.mean(c ** 2)) > 0.005]   # drop silence
        cut = int(0.8 * len(clips))                                      # last part for validation
        fit += clips[:cut]; held += clips[cut:]
    sets[cls] = fit, held
    print(f'{cls}: {len(fit)} training clips, {len(held)} validation clips')

most = [max(len(v[i]) for v in sets.values()) for i in (0, 1)]
for label, cls in enumerate(CLASSES, 1):
    fit, held = sets[cls]
    for c in fit * round(most[0] / len(fit)):                        # classes balanced
        p = sns_baig.preprocess(c, fs)
        for _ in range(REPS):
            y = apply_channel(p, str(rng.choice(['awgn', 'rayleigh', 'nakagami'])), rng.uniform(0, 20),
                              {'m': rng.uniform(0.5, 4.0)}, rng)
            train += [(sns_baig.extract_logmel(p), label), (sns_baig.extract_logmel(y), label)]
    val += [(sns_baig.extract_logmel(sns_baig.preprocess(c, fs)), label)
            for c in held] * (REPS * round(most[1] / len(held)))


def arrays(pairs):
    X = np.stack([f for f, _ in pairs], axis=-1)[:, :, None, :].astype(np.float32)
    return X, np.array([l for _, l in pairs], np.uint8)[:, None]


X, y = arrays(train)
savemat(os.path.join(FEAT, 'train_mic.mat'), {'X': X, 'y': y})
X, y = arrays(val)
d = loadmat(os.path.join(FEAT, 'val.mat'))
savemat(os.path.join(FEAT, 'val_mic.mat'), {'X': np.concatenate([d['X'], X], axis=3), 'y': np.concatenate([d['y'], y])})
