"""Simple alternatives to the CNN: a small one-hidden-layer neural network (MLP).
  mlp_bands : mean and std of each of the 64 mel bands (128 numbers), computed from X
  mlp_F     : Baig's 45 handcrafted features (ZCR, RMS, energy, MFCC statistics)
Usage: python rehan/baseline.py [--feat data/features]"""
import argparse, os, sys
import numpy as np, pandas as pd
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, f1_score

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from sns_cnn.data import load_split


def band_features(X):
    """(N,1,64,198) -> (N,128): per-band mean and std over time."""
    return np.concatenate([X[:, 0].mean(axis=2), X[:, 0].std(axis=2)], axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--feat', default=os.path.join(HERE, '..', 'data', 'features'))
    ap.add_argument('--out', default=os.path.join(HERE, '..', 'results', 'rehan', 'baseline_metrics.csv'))
    a = ap.parse_args()
    Xtr, ytr, dtr = load_split(os.path.join(a.feat, 'train.mat'))
    Xte, yte, dte = load_split(os.path.join(a.feat, 'test.mat'))
    rows = []
    for name, tr, te in [('mlp_bands', band_features(Xtr), band_features(Xte)),
                         ('mlp_F', dtr['F'], dte['F'])]:
        net = make_pipeline(StandardScaler(),
                            MLPClassifier((32,), alpha=1e-3, max_iter=1000, random_state=0))
        net.fit(tr, ytr); p = net.predict(te)
        rows.append(dict(model=name, inputs=tr.shape[1], accuracy=accuracy_score(yte, p),
                         macro_f1=f1_score(yte, p, average='macro')))
    df = pd.DataFrame(rows); print(df.to_string(index=False))
    os.makedirs(os.path.dirname(a.out), exist_ok=True); df.to_csv(a.out, index=False)


if __name__ == '__main__':
    main()
