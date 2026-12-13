"""AWGN test: clean-trained vs noise-trained MLP. Usage: python rehan/noise_test.py"""
import glob, os, subprocess, sys, tempfile, wave
import numpy as np
from scipy.io import savemat

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(ROOT, 'baig', 'py'), os.path.join(ROOT, 'shammas')]
import sns_baig
import logmel_fit   # matches the OneDrive features
from classify import predict


def clips(split):
    for k, c in enumerate(sns_baig.CLASSES):
        for f in sorted(glob.glob(os.path.join(ROOT, 'data', 'clips', split, c, '*.wav'))):
            with wave.open(f) as w:
                yield np.frombuffer(w.readframes(w.getnframes()), np.int16) / 32768.0, k


def add_noise(x, snr, rng):
    return x + np.sqrt(np.mean(x**2) / 10**(snr / 10)) * rng.standard_normal(x.size)


def spec(x):
    return logmel_fit.extract_logmel(sns_baig.preprocess(x, 16000))


def main():
    with tempfile.TemporaryDirectory() as tmp:
        rng = np.random.default_rng(1)
        for split in ['train', 'val']:
            X, y = [], []
            for x, k in clips(split):
                for v in [x, add_noise(x, rng.uniform(0, 20), rng)]:
                    X.append(spec(v)); y.append(k + 1)
            savemat(os.path.join(tmp, f'{split}.mat'),
                    {'X': np.stack(X, -1)[:, :, None, :], 'y': np.array(y, np.uint8)[:, None]})
        noisy = os.path.join(tmp, 'noisy.pt')
        subprocess.run([sys.executable, os.path.join(HERE, 'train.py'),
                        '--train', os.path.join(tmp, 'train.mat'), '--val', os.path.join(tmp, 'val.mat'),
                        '--out', noisy, '--plot', os.path.join(tmp, 'p.png')], check=True, stdout=subprocess.DEVNULL)

        test, rng = list(clips('test')), np.random.default_rng(0)
        y = np.array([k for _, k in test])
        rows = ['snr_db,clean_trained,noise_trained']
        for snr in [None, 30, 20, 10, 0]:
            X = np.stack([spec(x if snr is None else add_noise(x, snr, rng)) for x, _ in test])[:, None]
            acc = [(predict(X, m).argmax(1) == y).mean()
                   for m in [os.path.join(ROOT, 'models', 'mlp_model.pt'), noisy]]
            rows.append(f"{'clean' if snr is None else snr},{acc[0]:.4f},{acc[1]:.4f}")
    print('\n'.join(rows))
    with open(os.path.join(ROOT, 'results', 'rehan', 'noise_test.csv'), 'w') as f:
        f.write('\n'.join(rows) + '\n')


if __name__ == '__main__':
    main()
