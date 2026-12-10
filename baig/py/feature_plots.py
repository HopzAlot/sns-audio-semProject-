"""feature_plots.py - feature analysis figures (TASKS_Baig step 9).

Outputs in results/baig/:
  features_boxplots.png   - per-class boxplots of ZCR, RMS, energy, MFCC 1-4
  examples_per_class.png  - one example per class: waveform + log-mel + MFCC

Reads data/features/{train,val,test}.mat (produced by build_features.py /
build_features.m). Run after building features.

Usage:
    python baig/py/feature_plots.py
"""
import argparse, os, sys
import numpy as np
from scipy.io import loadmat

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, HERE)
import sns_baig

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

COLORS = {'speech': '#1f77b4', 'music': '#2ca02c', 'noise': '#d62728'}
CLS_IDX = {'speech': 0, 'music': 1, 'noise': 2}


def load_all(features_dir):
    data = {}
    for split in ('train', 'val', 'test'):
        p = os.path.join(features_dir, f'{split}.mat')
        if not os.path.exists(p):
            raise SystemExit(f'missing {p}; run build_features.py first')
        d = loadmat(p)
        data[split] = {'X': d['X'], 'y': d['y'].ravel(), 'F': d['F']}
    return data


def boxplots(data, out):
    names = sns_baig.FEAT_NAMES
    # column indices in F: zcr_mean=0, rms_mean=2, energy_mean=4,
    # mfcc1_mean=6 .. mfcc4_mean=9
    cols = [0, 2, 4, 6, 7, 8, 9]
    labels = [names[c] for c in cols]

    fig, axes = plt.subplots(2, 4, figsize=(13, 5.4))
    panels = list(zip(axes.ravel(), [
        'zcr_mean', 'rms_mean', 'energy_mean',
        'mfcc1_mean', 'mfcc2_mean', 'mfcc3_mean', 'mfcc4_mean',
        'class counts']))
    for ax, what in panels:
        if what == 'class counts':
            per = {c: int((np.concatenate([d['y'] for d in data.values()]) == i + 1).sum())
                   for i, c in enumerate(sns_baig.CLASSES)}
            ax.bar(per.keys(), per.values(),
                   color=[COLORS[c] for c in sns_baig.CLASSES])
            ax.set_title('Clips per class (all splits)')
            ax.set_ylabel('clips')
        else:
            col = names.index(what)
            allvals, pos = [], []
            for cls in sns_baig.CLASSES:
                lab = CLS_IDX[cls] + 1
                vals = np.concatenate(
                    [d['F'][d['y'] == lab, col]
                     for d in data.values() if d['F'].shape[1] > col])
                allvals.append(vals)
                pos.append(CLS_IDX[cls])
            art = ax.boxplot(allvals, positions=pos, showfliers=False,
                             patch_artist=True)
            for cls in sns_baig.CLASSES:
                art['boxes'][CLS_IDX[cls]].set_facecolor(COLORS[cls])
                art['boxes'][CLS_IDX[cls]].set_alpha(0.4)
            ax.set_xticks(pos)
            ax.set_xticklabels(sns_baig.CLASSES, rotation=20)
            ax.set_title(what)
            ax.grid(True, axis='y', alpha=0.3)
            ax.set_ylabel('value')
    fig.suptitle('Per-class distribution of summary features '
                 '(mean + std of ZCR/RMS/energy, mean of MFCC 1-4)',
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out, dpi=150, bbox_inches='tight'); plt.close(fig)
    print(f'  {out}')


def examples(clips_root, out, n_frames_show=64):
    """One example per class, processed through the real pipeline:
    waveform + log-mel spectrogram + the 13 MFCC series, all from the
    same clip. This is exactly the "waveform + spectrogram + MFCC image
    per class" figure the brief asks for."""
    def load_wav(path):
        import wave
        with wave.open(path, 'rb') as w:
            sr = w.getframerate(); n = w.getnframes()
            data = np.frombuffer(w.readframes(n), dtype=np.int16)
        return data.astype(np.float64) / 32768.0, sr

    fig = plt.figure(figsize=(13, 6.4))
    shown = 0
    for i, cls in enumerate(sns_baig.CLASSES):
        # pick a representative val clip
        cdir = os.path.join(clips_root, 'val', cls)
        if not os.path.isdir(cdir):
            cdir = os.path.join(clips_root, 'train', cls)
        names = sorted(f for f in os.listdir(cdir) if f.endswith('.wav'))
        if not names:
            print(f'  [warn] no clips for {cls}; skipping its row')
            continue
        raw, sr = load_wav(os.path.join(cdir, names[len(names) // 2]))
        x = sns_baig.preprocess(raw, sr)
        S = sns_baig.extract_logmel(x)
        feat = sns_baig.extract_features(x)
        mfcc = feat['mfcc']

        wv = fig.add_subplot(3, 3, i * 3 + 1)
        wv.plot(np.arange(len(x)) / sns_baig.FS, x, color=COLORS[cls], lw=0.6)
        wv.set(title=f'{cls}: waveform (2 s)',
               xlabel='time (s)', ylabel='amplitude')
        wv.set_xlim(0, 2); wv.grid(True, alpha=0.3)

        im = fig.add_subplot(3, 3, i * 3 + 2)
        im.imshow(S.T, aspect='auto', cmap='magma', origin='lower',
                  interpolation='nearest')
        im.set(title=f'{cls}: log-mel spectrogram (64 x 198)',
               xlabel='frame', ylabel='mel bin')
        im.set_xticks([])

        mf = fig.add_subplot(3, 3, i * 3 + 3)
        mf.imshow(mfcc[:, :n_frames_show].T, aspect='auto',
                  cmap='coolwarm', origin='lower')
        mf.set(title=f'{cls}: MFCC 1-13 (first {n_frames_show} frames)',
               xlabel='frame', ylabel='MFCC #')
        mf.set_yticks(range(0, 13, 2))
        shown += 1
    fig.suptitle('One example per class: waveform, log-mel, and MFCCs',
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out, dpi=150, bbox_inches='tight'); plt.close(fig)
    print(f'  {out}  ({shown}/3 classes)')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=ROOT)
    ap.add_argument('--features', default=os.path.join(ROOT, 'data', 'features'))
    ap.add_argument('--clips', default=os.path.join(ROOT, 'data', 'clips'))
    ap.add_argument('--out', default=os.path.join(ROOT, 'results', 'baig'))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    data = load_all(a.features)
    boxplots(data, os.path.join(a.out, 'features_boxplots.png'))
    try:
        examples(a.clips, os.path.join(a.out, 'examples_per_class.png'))
    except Exception as e:
        print(f'  [warn] examples_per_class failed: {e}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
