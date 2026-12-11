"""test_format.py - prove the .mat files Baig writes load through Rehan's
actual pipeline (rehan/sns_cnn/data.py + model.py), so the hand-off cannot
break. Run from the repo root:

    python baig/py/test_format.py

Exit 0 = all checks pass.
"""
import os, sys
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, ROOT)

import sns_baig   # this package
from scipy.io import loadmat

def main():
    # 1. Build a tiny split with the procedural generator (stand-in data)
    rng = np.random.default_rng(0)
    X_list, y_list, F_list, files = [], [], [], []
    for cls, lab in [('speech', 1), ('music', 2), ('noise', 3)]:
        for i in range(4):
            x = _gen(cls, rng, n=16000*2)
            X_list.append(sns_baig.extract_logmel(x))
            y_list.append(np.uint8(lab))
            F_list.append(sns_baig.extract_features(x)['vec'])
            files.append(f'{cls}/{i}.wav')
    payload = sns_baig.pack_split(X_list, y_list, F_list, files)
    out = os.path.join(ROOT, 'tmp', '_test_split.mat')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    sns_baig.save_split(out, payload)

    # 2. Load it back the way Rehan's code does
    rehan_root = os.path.join(ROOT, 'rehan')
    sys.path.insert(0, rehan_root)
    from sns_cnn.data import load_split, load_specs, band_stats, normalise

    X, y, d = load_split(out)
    assert X.shape == (12, 1, 64, 198), f'X shape {X.shape}'
    assert X.dtype == np.float32, f'X dtype {X.dtype}'
    assert X.ndim == 4
    assert set(np.unique(y)) <= {0, 1, 2}, f'y values {np.unique(y)}'
    assert X.dtype == np.float32 and d['y'].dtype == np.uint8
    assert d['F'].shape == (12, 45), f"F shape {d['F'].shape}"
    # featNames is 1x45, files is Nx1 (README sec 4.2) -> cell-of-char
    assert d['featNames'].shape == (1, 45), f"featNames {d['featNames'].shape}"
    assert d['files'].shape == (12, 1), f"files {d['files'].shape}"

    # 3. Run it through the actual CNN to confirm the shapes flow end-to-end
    from sns_cnn.model import AudioCNN
    import torch
    net = AudioCNN(n_classes=3)
    mean, std = band_stats(X)
    xt = torch.from_numpy(normalise(X, mean, std))
    with torch.no_grad():
        logits = net(xt)
    assert logits.shape == (12, 3), f'logits {logits.shape}'

    print('PASS: .mat loads into Rehan pipeline, X', X.shape,
          'y', y.shape, 'F', d['F'].shape, '-> CNN logits', logits.shape)
    return 0

def _gen(cls, rng, n):
    """Procedural 2 s clip. Good-enough stand-ins until real OneDrive data."""
    t = np.arange(n) / 16000.0
    if cls == 'speech':
        f0 = np.cumsum(rng.uniform(100, 220) * (1 + 0.2*np.sin(2*np.pi*1.5*t))) / 16000
        x = sum(np.sin(2*np.pi*k*f0)/k for k in range(1, 12))
        x *= (0.5 + 0.5*np.sin(2*np.pi*rng.uniform(3.5, 4.5)*t))**2
    elif cls == 'music':
        x = np.zeros(n); pos = 0
        while pos < n:
            L = int(rng.uniform(0.25, 0.5) * 16000)
            root = rng.uniform(110, 440); seg = np.arange(min(L, n-pos)) / 16000
            for ratio in [1, 1.25, 1.5]:
                for h in range(1, 5):
                    x[pos:pos+L] += np.sin(2*np.pi*root*ratio*h*seg)/h
            x[pos:pos+L] *= np.exp(-2*seg); pos += L
    else:
        x = rng.standard_normal(n) * (0.6 + 0.4*np.sin(2*np.pi*rng.uniform(0.3, 1.0)*t))
    return x / (np.max(np.abs(x)) + 1e-9)

if __name__ == '__main__':
    sys.exit(main())
