"""Per-class feature boxplots and one example per class -> results/baig/."""
import glob, os, sys, wave
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.io import loadmat

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import sns_baig

OUT = os.path.join(ROOT, 'results', 'baig')
os.makedirs(OUT, exist_ok=True)
C = sns_baig.CLASSES

d = [loadmat(os.path.join(ROOT, 'data', 'features', f'{s}.mat')) for s in ('val', 'test')]
F = np.concatenate([m['F'] for m in d]); y = np.concatenate([m['y'].ravel() for m in d])
picks = [('ZCR (crossings/frame)', 0), ('RMS', 2), ('Energy', 4), ('MFCC 1', 6), ('MFCC 2', 7), ('MFCC 3', 8)]
fig, ax = plt.subplots(2, 3, figsize=(10, 6))
for a, (name, col) in zip(ax.ravel(), picks):
    a.boxplot([F[y == k, col] for k in (1, 2, 3)], showfliers=False)
    a.set_xticks([1, 2, 3], C); a.set_title(f'{name}, clip mean'); a.grid(alpha=.3)
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'features_boxplots.png'), dpi=150); plt.close(fig)

fig, ax = plt.subplots(3, 3, figsize=(12, 8))
for row, c in zip(ax, C):
    path = sorted(glob.glob(os.path.join(ROOT, 'data', 'clips', 'test', c, '*.wav')))[0]
    with wave.open(path) as w:
        x = sns_baig.preprocess(np.frombuffer(w.readframes(w.getnframes()), np.int16) / 32768.0, w.getframerate())
    row[0].plot(np.arange(len(x)) / 16000, x, lw=.5); row[0].set(title=f'{c}: waveform', xlabel='time (s)')
    row[1].imshow(sns_baig.extract_logmel(x), origin='lower', aspect='auto', extent=[0, 2, 0, 64])
    row[1].set(title=f'{c}: log-mel', xlabel='time (s)', ylabel='mel band')
    mfcc = sns_baig.extract_features(x)['mfcc']
    row[2].imshow(mfcc[1:], origin='lower', aspect='auto', extent=[0, 2, 1.5, 13.5], cmap='coolwarm')
    row[2].set(title=f'{c}: MFCC 2-13', xlabel='time (s)', ylabel='coefficient')
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'examples_per_class.png'), dpi=130)
print('wrote feature figures')
