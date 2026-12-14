"""Classify your own audio. Usage: python demo/classify_wav.py [--mic] file1.wav [file2.wav ...]"""
import os, sys
import numpy as np
from scipy.io import wavfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, 'rehan'), os.path.join(ROOT, 'baig', 'py')]
import sns_baig
from classify import predict
from sns_cnn.config import CLASSES

MODEL = os.path.join(ROOT, 'models', 'mlp_model_channel.pt')


def read(path):
    fs, x = wavfile.read(path)
    if x.dtype == np.uint8:
        x = (x.astype(np.float64) - 128) / 128
    elif np.issubdtype(x.dtype, np.integer):
        x = x / np.iinfo(x.dtype).max
    x = np.asarray(x, np.float64)
    return (x.mean(axis=1) if x.ndim == 2 else x), fs


def main(paths):
    global MODEL
    if '--mic' in paths:   # model that also learned our own microphone
        MODEL = os.path.join(ROOT, 'models', 'mlp_model_mic.pt')
    for path in (p for p in paths if p != '--mic'):
        x, fs = read(path)
        step = 2 * fs
        parts = [x[i:i + step] for i in range(0, max(len(x) - step // 2, 1), step)]
        X = np.stack([sns_baig.extract_logmel(sns_baig.preprocess(p, fs)) for p in parts])[:, None]
        P = predict(X, MODEL)
        mean = P.mean(axis=0)
        print(f'{os.path.basename(path)}: {CLASSES[int(mean.argmax())]}  '
              + '  '.join(f'{c} {v:.2f}' for c, v in zip(CLASSES, mean)))
        if len(parts) > 1:
            print('  per 2 s:', ' '.join(CLASSES[int(p.argmax())] for p in P))


if __name__ == '__main__':
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1:])
