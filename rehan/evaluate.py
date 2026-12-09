"""python rehan/evaluate.py [--test test.mat] [--model models/cnn_model.pt] [--tag cnn]"""
import argparse, os, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sns_cnn.config import CLASSES
from sns_cnn.data import load_split
from classify import predict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--test', default=os.path.join(ROOT, 'data', 'features', 'test.mat'))
    ap.add_argument('--model', default=os.path.join(ROOT, 'models', 'cnn_model.pt'))
    ap.add_argument('--tag', default='cnn'); ap.add_argument('--outdir', default=os.path.join(ROOT, 'results', 'rehan'))
    a = ap.parse_args()
    X, y, _ = load_split(a.test); pred = predict(X, a.model).argmax(1)
    print(classification_report(y, pred, target_names=CLASSES, digits=4))
    rep = classification_report(y, pred, target_names=CLASSES, output_dict=True)
    os.makedirs(a.outdir, exist_ok=True)
    pd.DataFrame(rep).T.to_csv(os.path.join(a.outdir, f'{a.tag}_metrics.csv'))
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay(confusion_matrix(y, pred), display_labels=CLASSES).plot(ax=ax, cmap='Blues', colorbar=False)
    ax.set_title(f'Test confusion matrix (acc {np.mean(y == pred):.3f})'); fig.tight_layout()
    fig.savefig(os.path.join(a.outdir, f'{a.tag}_confusion.png'), dpi=150)


if __name__ == '__main__':
    main()
