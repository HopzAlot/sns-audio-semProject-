"""filter_plots.py - filter study figure (TASKS_Baig step 4).

Plots the magnitude/phase response of the LPF, HPF and BPF used in
preprocess_audio, plus a before/after spectrogram of one clip.
Outputs results/baig/filters_lp.png, _hp.png, _bp.png, before_after_spec.png

This is the Python mirror of baig/filter_plots.m (which needs MATLAB).

Usage:
    python baig/py/filter_plots.py
"""
import argparse, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, HERE)
import sns_baig
from synthetic_audio import gen_clip

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.signal import butter, freqz, filtfilt

FS = sns_baig.FS


def magnitude_phase_plot(b, a, title, out):
    W = np.linspace(0, FS / 2, 4096)
    H = 1.0
    if b is not None:
        H = freqz(b, a, worN=4096, fs=FS)[0]
    W = np.linspace(0, FS / 2, len(H))
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    ax[0].plot(W, 20 * np.log10(np.abs(H) + 1e-12))
    ax[0].axhline(-3, color='k', lw=0.5, ls=':')
    for fc in (50, 7500):
        ax[0].axvline(fc, color='r', lw=0.5, ls='--',
                      label=f'{fc} Hz')
    ax[0].set(xlabel='Hz', ylabel='dB', title=title + ' - magnitude',
              xlim=(0, 10000), ylim=(-100, 5))
    ax[0].grid(True, alpha=0.4); ax[0].legend()
    ph = np.angle(H)
    ax[1].plot(W, np.degrees(ph))
    ax[1].set(xlabel='Hz', ylabel='deg', title='Phase',
              xlim=(0, 10000), ylim=(-180, 180))
    ax[1].grid(True, alpha=0.4)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches='tight'); plt.close(fig)
    print(f'  {out}')


def before_after_spec(x_raw, x_proc, out, sr):
    # crude log-mel spec via the project's own function (after), and a plain
    # STFT (before) so the contrast is visible.
    def stft_spec(x, sr):
        n = 512; hop = 256
        frames = [x[i:i + n] * np.hanning(n)
                  for i in range(0, len(x) - n + 1, hop)]
        S = np.stack([np.abs(np.fft.rfft(f)) / n for f in frames])
        return 20 * np.log10(S + 1e-6)
    S_before = stft_spec(x_raw[:len(x_raw) % 256 + 512], sr)
    S_after = stft_spec(x_proc[:len(x_proc) % 256 + 512], FS)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    for a_, S, t in ((ax[0], S_before, 'Before (raw, ' + str(sr) + ' Hz)'),
                     (ax[1], S_after, 'After band-pass 50-7.5 kHz + norm')):
        im = a_.imshow(S, origin='lower', aspect='auto', cmap='magma',
                       extent=[0, 1, 0, sr / 2], vmin=-60, vmax=0)
        a_.set(xlabel='time (s)', title=t, ylabel='dB (ref max)')
    fig.colorbar(im, ax=ax, orientation='horizontal', pad=0.05)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches='tight'); plt.close(fig)
    print(f'  {out}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=ROOT)
    ap.add_argument('--out', default=os.path.join(ROOT, 'results', 'baig'))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    W = FS / 2
    b_lp, a_lp = butter(4, 7500 / W)
    b_hp, a_hp = butter(4, 50 / W, btype='high')
    b_bp, a_bp = butter(4, [50 / W, 7500 / W], btype='bandpass')

    print('filter responses:')
    magnitude_phase_plot(b_lp, a_lp, 'Low-pass 7.5 kHz, 4th-order Butterworth',
                         os.path.join(a.out, 'filters_lp.png'))
    magnitude_phase_plot(b_hp, a_hp, 'High-pass 50 Hz, 4th-order Butterworth',
                         os.path.join(a.out, 'filters_hp.png'))
    magnitude_phase_plot(b_bp, a_bp, 'Band-pass 50 Hz - 7.5 kHz, 4th-order Butterworth',
                         os.path.join(a.out, 'filters_bp.png'))

    # before/after on one noisy speech-like clip
    rng = np.random.default_rng(0)
    x = gen_clip('speech', rng)
    # add a low rumble + high hiss to make the filter effect visible
    t = np.arange(len(x)) / FS
    x_raw = x + 0.03 * np.sin(2 * np.pi * 60 * t) + 0.005 * rng.standard_normal(len(x))
    x_proc = sns_baig.preprocess_full(x_raw, FS)
    before_after_spec(x_raw, x_proc,
                      os.path.join(a.out, 'before_after_spec.png'), FS)
    return 0


if __name__ == '__main__':
    sys.exit(main())
