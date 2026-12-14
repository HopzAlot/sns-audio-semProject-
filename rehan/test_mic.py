"""Accuracy on the own-microphone test recordings (data/own/*_test.wav)."""
import os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, d) for d in ('demo', 'rehan', os.path.join('baig', 'py'))]
import sns_baig
from classify import predict
from classify_wav import read
from sns_cnn.config import CLASSES

for m in ('mlp_model', 'mlp_model_channel', 'mlp_model_mic'):
    row, right, total = [], 0, 0
    for k, cls in enumerate(CLASSES):
        x, fs = read(os.path.join(ROOT, 'data', 'own', f'{cls}_test.wav'))
        X = np.stack([sns_baig.extract_logmel(sns_baig.preprocess(x[i:i + 2 * fs], fs))
                      for i in range(0, len(x) - 2 * fs + 1, 2 * fs)])[:, None]
        hit = int((predict(X, os.path.join(ROOT, 'models', m + '.pt')).argmax(1) == k).sum())
        row.append(f'{cls} {hit}/{len(X)}'); right += hit; total += len(X)
    print(f'{m:18s}', '  '.join(row), f' total {right}/{total}')
