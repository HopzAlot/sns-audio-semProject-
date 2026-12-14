"""Filter responses and a before/after spectrogram -> results/baig/."""
import glob, os, sys, wave
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.signal import butter, freqz, filtfilt

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, 'results', 'baig')
FS = 16000
os.makedirs(OUT, exist_ok=True)

FILTERS = {'lp': ('Low-pass 7.5 kHz', butter(4, 7500, 'low', fs=FS)),
           'hp': ('High-pass 50 Hz', butter(4, 50, 'high', fs=FS)),
           'bp': ('Band-pass 50 Hz - 7.5 kHz', butter(4, [50, 7500], 'bandpass', fs=FS))}

f = np.logspace(1, np.log10(FS / 2 - 1), 2000)
for key, (title, (b, a)) in FILTERS.items():
    _, H = freqz(b, a, worN=f, fs=FS)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    ax[0].semilogx(f, 20 * np.log10(np.abs(H) + 1e-9)); ax[0].set(ylim=(-80, 5), ylabel='dB', title=f'{title}: magnitude')
    ax[1].semilogx(f, np.degrees(np.unwrap(np.angle(H)))); ax[1].set(ylabel='degrees', title='Phase (one pass)')
    for x in ax:
        x.set_xlabel('Hz'); x.grid(alpha=.3, which='both')
    fig.tight_layout(); fig.savefig(os.path.join(OUT, f'filters_{key}.png'), dpi=150); plt.close(fig)

path = sorted(glob.glob(os.path.join(ROOT, 'data', 'clips', 'test', 'speech', '*.wav')))[0]
with wave.open(path) as w:
    x = np.frombuffer(w.readframes(w.getnframes()), np.int16) / 32768.0
t = np.arange(len(x)) / FS
noisy = x + 0.3 * np.sin(2 * np.pi * 25 * t) + 0.05 * np.sin(2 * np.pi * 7800 * t)
clean = filtfilt(*FILTERS['bp'][1], noisy)
fig, ax = plt.subplots(2, 2, figsize=(10, 6), sharex=True)
for row, (name, s) in enumerate([('Before', noisy), ('After band-pass', clean)]):
    ax[row, 0].plot(t, s, lw=.5); ax[row, 0].set(ylim=(-1.1, 1.1), ylabel='amplitude', title=f'{name}: waveform')
    ax[row, 1].specgram(s, NFFT=512, Fs=FS, noverlap=384, vmin=-110, vmax=-30)
    ax[row, 1].set(ylabel='Hz', title=f'{name}: spectrogram')
for x in ax[1]:
    x.set_xlabel('time (s)')
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'before_after_spec.png'), dpi=150)
print('wrote filter figures')
