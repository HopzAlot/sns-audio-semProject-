"""Extra comparison for the report: a small neural network on Baig's 45 handcrafted features F
(ZCR, RMS, energy, MFCC statistics). The main model is trained by train.py.
Usage: python rehan/baseline.py [--feat data/features]"""
import argparse, os, sys
import numpy as np, pandas as pd
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, f1_score

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from sns_cnn.data import load_split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--feat', default=os.path.join(HERE, '..', 'data', 'features'))
    ap.add_argument('--out', default=os.path.join(HERE, '..', 'results', 'rehan', 'baseline_metrics.csv'))
    a = ap.parse_args()
    _, ytr, dtr = load_split(os.path.join(a.feat, 'train.mat'))
    _, yte, dte = load_split(os.path.join(a.feat, 'test.mat'))
    rows = []
    for name, tr, te in [('mlp_F', dtr['F'], dte['F'])]:
        net = make_pipeline(StandardScaler(),
                            MLPClassifier((32,), alpha=1e-3, max_iter=1000, random_state=0))
        net.fit(tr, ytr); p = net.predict(te)
        rows.append(dict(model=name, inputs=tr.shape[1], accuracy=accuracy_score(yte, p),
                         macro_f1=f1_score(yte, p, average='macro')))
    df = pd.DataFrame(rows); print(df.to_string(index=False))
    os.makedirs(os.path.dirname(a.out), exist_ok=True); df.to_csv(a.out, index=False)


if __name__ == '__main__':
    main()
