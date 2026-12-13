"""shift_pitch.py - pitch shifting by resampling and by phase vocoder (Shammas)."""
import os, sys
import numpy as np
from scipy.signal import resample
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)

def _ratio(semitones): return 2.0 ** (semitones / 12.0)

def time_stretch(x, factor, n_fft=1024, ha=256):
    """phase-vocoder time stretch: output length ~ factor * len(x), pitch unchanged."""
    x = np.pad(np.asarray(x, float), (n_fft, n_fft))
    hs = int(round(ha * factor)); win = np.hanning(n_fft)
    nfr = 1 + (len(x) - n_fft) // ha
    S = np.stack([np.fft.rfft(win * x[i*ha:i*ha+n_fft]) for i in range(nfr)])
    omega = 2 * np.pi * ha * np.arange(S.shape[1]) / n_fft
    out = np.zeros(hs * (nfr - 1) + n_fft); wsum = np.zeros_like(out)
    ph = np.angle(S[0]).copy()
    for i in range(nfr):
        if i > 0:
            d = np.angle(S[i]) - np.angle(S[i-1]) - omega
            d -= 2 * np.pi * np.round(d / (2 * np.pi))
            ph += (omega + d) * hs / ha
        fr = np.fft.irfft(np.abs(S[i]) * np.exp(1j * ph), n_fft) * win
        out[i*hs:i*hs+n_fft] += fr; wsum[i*hs:i*hs+n_fft] += win ** 2
    out /= np.maximum(wsum, 1e-8)
    return out[int(n_fft * factor):int(n_fft * factor) + int(round((len(x) - 2*n_fft) * factor))]

def shift_pitch(x, fs, semitones, method='resample'):
    x = np.asarray(x, float).ravel(); r = _ratio(semitones)
    if method == 'resample':                   # plays faster/slower: duration changes by 1/r
        return resample(x, int(round(len(x) / r)))
    if method == 'phasevocoder':               # stretch by r, then resample back: same duration
        return resample(time_stretch(x, r), len(x))
    raise ValueError(method)

if __name__ == '__main__':
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    from detect_pitch import detect_pitch, harmonic, read_wav
    ROOT = os.path.abspath(os.path.join(HERE, '..')); FS = 16000
    x = harmonic(lambda t: 220 + 0 * t, dur=1.0, nh=6)
    fig, axs = plt.subplots(1, 3, figsize=(14, 4))
    for ax, (nm, y) in zip(axs, [('original 220 Hz', x),
                                 ('resample +12 st', shift_pitch(x, FS, 12, 'resample')),
                                 ('phase vocoder +12 st', shift_pitch(x, FS, 12, 'phasevocoder'))]):
        f0, _ = detect_pitch(y, FS, 'autocorr')
        print(f'{nm:22s} duration {len(y)/FS:.3f}s  median f0 {np.nanmedian(f0):.1f} Hz')
        ax.specgram(y, NFFT=512, Fs=FS, noverlap=384); ax.set_ylim(0, 4000); ax.set_title(nm)
    plt.tight_layout(); plt.savefig(os.path.join(ROOT, 'results', 'shammas', 'pitch_shift_demo.png'), dpi=150)
    sp = read_wav(os.path.join(ROOT, 'data', 'clips', 'test/speech/libri_6930_00011_c003.wav'))
    for m in ('resample', 'phasevocoder'):
        for s in (-4, 4):
            y = shift_pitch(sp, FS, s, m)
            print(f'speech {m:12s} {s:+d} st: {len(y)/FS:.2f}s, median f0 {np.nanmedian(detect_pitch(y, FS, "autocorr")[0]):.1f} Hz')
    print('speech original median f0', np.nanmedian(detect_pitch(sp, FS, 'autocorr')[0]))