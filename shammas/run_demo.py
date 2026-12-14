"""run_demo.py - demo: 6 clips, clean vs Rayleigh 5 dB (Shammas).
Usage: python shammas/run_demo.py [--model models/mlp_model_channel.pt] [--snr 5] [--play]"""
import os, sys, glob, wave, argparse, tempfile
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, '..'))
for p in ('rehan', 'baig/py', 'shammas'):
    sys.path.insert(0, os.path.join(ROOT, p))
import sns_baig
from apply_channel import apply_channel
from detect_pitch import detect_pitch
from classify import predict

CLASSES = ['speech', 'music', 'noise']
ap = argparse.ArgumentParser()
ap.add_argument('--model', default=os.path.join(ROOT, 'models', 'mlp_model_channel.pt'))
ap.add_argument('--snr', type=float, default=5.0)
ap.add_argument('--play', action='store_true', help='play audio (Windows)')
a = ap.parse_args()

def classify(x):
    p = predict(sns_baig.extract_logmel(x)[None, None], a.model)[0]
    return CLASSES[int(p.argmax())], p

def read(path):
    with wave.open(path) as w:
        return np.frombuffer(w.readframes(w.getnframes()), np.int16) / 32768.0, w.getframerate()

def play(x):
    import winsound
    f = os.path.join(tempfile.gettempdir(), 'demo_play.wav')
    with wave.open(f, 'wb') as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())
    winsound.PlaySound(f, winsound.SND_FILENAME)

out = os.path.join(ROOT, 'results', 'shammas', 'demo'); os.makedirs(out, exist_ok=True)
rng = np.random.default_rng(3)
rows = []
for c in CLASSES:
    files = sorted(glob.glob(os.path.join(ROOT, 'data', 'clips', 'test', c, '*.wav')))
    for f in (files[len(files) // 4], files[3 * len(files) // 4]):
        raw, sr = read(f); x = sns_baig.preprocess(raw, sr)
        xc = apply_channel(x, 'rayleigh', a.snr, {'blockLen': 320}, rng)
        fig, axs = plt.subplots(3, 2, figsize=(11, 8))
        for col, (tag, sig) in enumerate([('clean', x), (f'Rayleigh {a.snr:g} dB', xc)]):
            lab, p = classify(sig)
            f0, t = detect_pitch(sig, 16000, 'autocorr')
            axs[0, col].plot(np.arange(len(sig)) / 16000, sig, lw=.5)
            axs[0, col].set_title(f'{tag}: predicted {lab}  (p={p.max():.2f})  [true: {c}]')
            axs[1, col].specgram(sig, NFFT=512, Fs=16000, noverlap=384); axs[1, col].set_ylim(0, 8000)
            axs[2, col].plot(t, f0, 'o', ms=3); axs[2, col].set_ylim(40, 520); axs[2, col].set_xlabel('time (s)')
            axs[0, col].set_ylabel('amplitude'); axs[1, col].set_ylabel('Hz'); axs[2, col].set_ylabel('f0 (Hz)')
            rows.append((os.path.basename(f), c, tag, lab, p.max()))
            if a.play: play(sig)
        plt.tight_layout(); plt.savefig(os.path.join(out, 'demo_' + os.path.basename(f)[:-4] + '.png'), dpi=120)
        plt.close(fig)

print(f"{'clip':42s} {'true':7s} {'condition':16s} {'pred':7s} conf")
for r in rows:
    print(f'{r[0]:42s} {r[1]:7s} {r[2]:16s} {r[3]:7s} {r[4]:.2f}')
print('figures in results/shammas/demo/')