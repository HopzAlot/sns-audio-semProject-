"""run_robustness.py - accuracy vs SNR under AWGN / Rayleigh / Nakagami (Shammas).
Pipeline per test clip: wav -> preprocess -> channel -> fitted log-mel -> model."""
import os, sys, glob, wave, argparse
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
for p in ('rehan', 'baig/py', 'shammas'):
    sys.path.insert(0, os.path.join(ROOT, p))
import sns_baig, logmel_fit
from apply_channel import apply_channel
from classify import predict

CLASSES = ['speech', 'music', 'noise']
ap = argparse.ArgumentParser()
ap.add_argument('--models', nargs='+', default=['mlp_model', 'mlp_model_channel'])
ap.add_argument('--seed', type=int, default=0)
a = ap.parse_args()
models = [m for m in a.models if os.path.exists(os.path.join(ROOT, 'models', m + '.pt'))]
print('models found:', models)

clips, y = [], []
for k, c in enumerate(CLASSES):
    for f in sorted(glob.glob(os.path.join(ROOT, 'data', 'clips', 'test', c, '*.wav'))):
        with wave.open(f) as w:
            raw = np.frombuffer(w.readframes(w.getnframes()), np.int16) / 32768.0
            clips.append(sns_baig.preprocess(raw, w.getframerate())); y.append(k)
y = np.array(y); print(len(clips), 'test clips', np.bincount(y))

channels = [('AWGN', 'awgn', {}), ('Rayleigh', 'rayleigh', {}), ('Nakagami m=0.5', 'nakagami', {'m': 0.5}),
            ('Nakagami m=1', 'nakagami', {'m': 1}), ('Nakagami m=2', 'nakagami', {'m': 2}),
            ('Nakagami m=4', 'nakagami', {'m': 4})]
snrs = [np.inf, 20, 10, 5, 0, -5]
rows, conf = [], {}
rng = np.random.default_rng(a.seed)
for cname, cm, p in channels:
    for snr in snrs:
        X = np.stack([logmel_fit.extract_logmel(apply_channel(x, cm, snr, {**p, 'blockLen': 320}, rng))
                      for x in clips])[:, None]
        for m in models:
            pred = predict(X, os.path.join(ROOT, 'models', m + '.pt')).argmax(1)
            r = dict(model=m, channel=cname, snr_db=snr, acc=(pred == y).mean())
            for k, c in enumerate(CLASSES):
                r['acc_' + c] = (pred[y == k] == k).mean()
            rows.append(r)
            if snr == 5 and cname in ('AWGN', 'Rayleigh'):
                conf[(m, cname)] = confusion_matrix(y, pred, labels=[0, 1, 2])
        print(f'{cname:15s} snr {snr:>5}  ' + '  '.join(f"{r['model']}: {r['acc']:.3f}" for r in rows[-len(models):]))

os.makedirs(os.path.join(ROOT, 'results', 'shammas'), exist_ok=True)
df = pd.DataFrame(rows)
df.to_csv(os.path.join(ROOT, 'results', 'shammas', 'robust_results.csv'), index=False)

# accuracy vs SNR: one panel per model, one line per channel
fig, axs = plt.subplots(1, len(models), figsize=(6 * len(models), 4.5), sharey=True, squeeze=False)
xs = [40, 20, 10, 5, 0, -5]          # inf plotted at 40 dB
for ax, m in zip(axs[0], models):
    for cname, _, _ in channels:
        d = df[(df.model == m) & (df.channel == cname)]
        ax.plot(xs, d.acc.values, 'o-', label=cname)
    ax.set_title(m); ax.set_xlabel('SNR (dB)  [40 = clean]'); ax.grid(alpha=.3); ax.invert_xaxis()
axs[0][0].set_ylabel('test accuracy'); axs[0][0].legend()
plt.tight_layout(); plt.savefig(os.path.join(ROOT, 'results', 'shammas', 'robust_accuracy_vs_snr.png'), dpi=150)

for (m, cname), cmx in conf.items():
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay(cmx, display_labels=CLASSES).plot(ax=ax, cmap='Blues', colorbar=False)
    ax.set_title(f'{m}, {cname}, 5 dB'); fig.tight_layout()
    fig.savefig(os.path.join(ROOT, 'results', 'shammas', f'robust_confusion_{m}_{cname}_5dB.png'), dpi=150)
print('saved results/shammas/robust_*')