"""Log-mel that reproduces the OneDrive train/val/test.mat (fitted filterbank)."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'baig', 'py'))
import sns_baig as s

A = np.load(os.path.join(HERE, 'melbank_fit.npy'))      # 64 x 257

def extract_logmel(x):
    return np.log(A @ s._power_spectrogram(x) + 1e-6).astype(np.float32)

if __name__ == '__main__':
    import wave
    from scipy.io import loadmat
    d = loadmat(os.path.join(HERE, '..', 'data', 'features', 'train.mat'))
    fl = [str(np.ravel(a)[0]) for a in d['files'].ravel()]
    ids = [k for k, f in enumerate(fl) if not f.endswith('_aug')][3::211][:10]
    for i in ids:
        w = wave.open(os.path.join(HERE, '..', 'data', 'clips', fl[i]))
        raw = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16) / 32768.0
        diff = np.abs(extract_logmel(s.preprocess(raw, w.getframerate())) - d['X'][:, :, 0, i])
        print(f'{fl[i][:40]:40s} max {diff.max():.3f}  mean {diff.mean():.4f}')