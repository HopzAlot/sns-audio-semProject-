"""detect_pitch.py - 3 pitch detectors + comparison (Shammas).
Frames 40 ms, hop 10 ms, f0 search 50-500 Hz. Unvoiced frames -> NaN."""
import os, sys, wave
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from apply_channel import apply_channel

FS, FRAME, HOP = 16000, 640, 160
FMIN, FMAX = 50.0, 500.0
LMIN, LMAX = int(FS / FMAX), int(FS / FMIN)          # 32 .. 320


def _frames(x):
    n = 1 + (len(x) - FRAME) // HOP
    return np.stack([x[i * HOP:i * HOP + FRAME] for i in range(n)])


def _first_peak(r, lo, hi, frac=0.9):
    """highest peak, but prefer the first local max >= frac*max (avoids octave-down errors)."""
    seg = r[lo:hi + 1]
    thr = frac * seg.max()
    for i in range(1, len(seg) - 1):
        if seg[i] >= thr and seg[i] >= seg[i - 1] and seg[i] >= seg[i + 1]:
            return lo + i
    return lo + int(seg.argmax())


def detect_pitch(x, fs=FS, method='autocorr', clarity=0.3, ceps_thr=0.1, gate=0.05):
    """-> f0 (Hz, NaN if unvoiced), t (s). method: 'autocorr' | 'cepstrum' | 'ncf'"""
    x = np.asarray(x, float).ravel()
    F = _frames(x)
    rms = np.sqrt((F ** 2).mean(1))
    f0 = np.full(len(F), np.nan)
    win = np.hamming(FRAME)
    for i, fr in enumerate(F):
        if rms[i] < gate * rms.max():
            continue
        fr = fr - fr.mean()
        if method == 'autocorr':
            S = np.fft.rfft(fr * win, 2048)
            r = np.fft.irfft(np.abs(S) ** 2)
            if r[0] <= 0: continue
            r = r / r[0]
            k = _first_peak(r, LMIN, LMAX)
            if r[k] > clarity: f0[i] = fs / k
        elif method == 'cepstrum':
            S = np.fft.rfft(fr * win, 1024)
            c = np.fft.irfft(np.log(np.abs(S) + 1e-10))
            k = LMIN + int(c[LMIN:LMAX + 1].argmax())
            if c[k] > ceps_thr: f0[i] = fs / k
        elif method == 'ncf':
            N = FRAME - LMAX
            a = fr[:N]; ea = a @ a
            if ea <= 0: continue
            cs = np.concatenate([[0], np.cumsum(fr ** 2)])
            r = np.zeros(LMAX + 1)
            for t in range(LMIN, LMAX + 1):
                b = fr[t:t + N]; eb = cs[t + N] - cs[t]
                r[t] = (a @ b) / np.sqrt(ea * eb + 1e-12)
            k = _first_peak(r, LMIN, LMAX)
            if r[k] > clarity: f0[i] = fs / k
        else:
            raise ValueError(method)
    t = (np.arange(len(F)) * HOP + FRAME // 2) / fs
    return f0, t


def harmonic(f0_fn, dur=1.0, nh=8):
    t = np.arange(int(dur * FS)) / FS
    ph = 2 * np.pi * np.cumsum(f0_fn(t)) / FS
    return sum(np.sin(k * ph) / k for k in range(1, nh + 1))


def read_wav(path):
    with wave.open(path) as w:
        return np.frombuffer(w.readframes(w.getnframes()), np.int16) / 32768.0


if __name__ == '__main__':
    import pandas as pd
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    ROOT = os.path.abspath(os.path.join(HERE, '..'))
    out = os.path.join(ROOT, 'results', 'shammas'); os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(0)
    methods = ['autocorr', 'cepstrum', 'ncf']
    sigs = {'110 Hz': lambda t: 110 + 0 * t, '220 Hz': lambda t: 220 + 0 * t,
            '440 Hz': lambda t: 440 + 0 * t, 'glide 100-300': lambda t: 100 + 200 * t}

    # ---- accuracy / robustness vs SNR ----
    rows = []
    for sname, fn in sigs.items():
        x = harmonic(fn)
        for snr in (np.inf, 30, 20, 10, 5, 0):
            for m in methods:
                gpe, mae = [], []
                for _ in range(1 if np.isinf(snr) else 5):
                    xn = x if np.isinf(snr) else apply_channel(x, 'awgn', snr, rng=rng)
                    f0, t = detect_pitch(xn, FS, m)
                    truth = fn(t)
                    bad = np.isnan(f0) | (np.abs(f0 - truth) > 0.2 * truth)
                    gpe.append(100 * bad.mean())
                    ok = ~np.isnan(f0) & ~bad
                    if ok.any(): mae.append(np.abs(f0[ok] - truth[ok]).mean())
                rows.append(dict(signal=sname, snr_db=snr, method=m, gpe_pct=np.mean(gpe),
                                 mae_hz=np.mean(mae) if mae else np.nan))
        print('done', sname)
    df = pd.DataFrame(rows); df.to_csv(os.path.join(out, 'pitch_error_table.csv'), index=False)
    s = df.groupby(['snr_db', 'method'])[['gpe_pct', 'mae_hz']].mean().unstack()
    print(s.round(2))

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    xs = {np.inf: 40, 30: 30, 20: 20, 10: 10, 5: 5, 0: 0}
    for m in methods:
        d = df[df.method == m].groupby('snr_db')[['gpe_pct', 'mae_hz']].mean()
        d = d.sort_index(ascending=False)
        xv = [xs[k] for k in d.index]
        ax[0].plot(xv, d.gpe_pct, 'o-', label=m); ax[1].plot(xv, d.mae_hz, 'o-', label=m)
    ax[0].set_ylabel('gross pitch error (% frames)'); ax[1].set_ylabel('mean abs error (Hz, correct frames)')
    for a in ax: a.set_xlabel('SNR (dB)  [40 = clean]'); a.grid(alpha=.3); a.invert_xaxis(); a.legend()
    plt.tight_layout(); plt.savefig(os.path.join(out, 'pitch_error_vs_snr.png'), dpi=150)

    # ---- f0 contours: speech / music / noise ----
    clips = {'speech': 'test/speech/libri_6930_00011_c003.wav',
             'music': 'test/music/gtzan_jazz_jazz.00005_c003.wav',
             'noise': 'test/noise/us8k_air_conditioner_00001_c000.wav'}
    fig, axs = plt.subplots(3, 1, figsize=(8, 8), sharex=True)
    for ax, (c, p) in zip(axs, clips.items()):
        x = read_wav(os.path.join(ROOT, 'data', 'clips', p))
        for m, mk in zip(methods, 'o^s'):
            f0, t = detect_pitch(x, FS, m)
            ax.plot(t, f0, mk, ms=3, label=m)
            print(f'{c:7s} {m:9s} voiced {100*np.mean(~np.isnan(f0)):5.1f}%  '
                  f'median f0 {np.nanmedian(f0) if (~np.isnan(f0)).any() else float("nan"):6.1f} Hz  '
                  f'f0 std {np.nanstd(f0) if (~np.isnan(f0)).any() else float("nan"):6.1f}')
        ax.set_ylabel('f0 (Hz)'); ax.set_title(c); ax.set_ylim(40, 520); ax.legend(loc='upper right')
    axs[-1].set_xlabel('time (s)'); plt.tight_layout()
    plt.savefig(os.path.join(out, 'pitch_contours.png'), dpi=150)
    print('saved pitch_error_table.csv, pitch_error_vs_snr.png, pitch_contours.png')