"""python rehan/train.py [--train train.mat] [--out models/cnn_model.pt] [--tag cnn]"""
import argparse, os, sys
import numpy as np, torch, torch.nn as nn
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sns_cnn.config import CLASSES
from sns_cnn.data import load_split, band_stats, normalise
from sns_cnn.model import AudioCNN


def run(net, X, y, lossf, opt=None, bs=32):
    net.train(opt is not None); tot = cor = 0
    idx = np.random.permutation(len(X)) if opt else np.arange(len(X))
    with torch.set_grad_enabled(opt is not None):
        for i in range(0, len(idx), bs):
            b = idx[i:i + bs]; out = net(torch.from_numpy(X[b])); yb = torch.from_numpy(y[b])
            loss = lossf(out, yb)
            if opt: opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(b); cor += (out.argmax(1) == yb).sum().item()
    return tot / len(X), cor / len(X)


def main():
    ap = argparse.ArgumentParser()
    f = os.path.join(ROOT, 'data', 'features')
    ap.add_argument('--train', default=os.path.join(f, 'train.mat')); ap.add_argument('--val', default=os.path.join(f, 'val.mat'))
    ap.add_argument('--out', default=os.path.join(ROOT, 'models', 'cnn_model.pt'))
    ap.add_argument('--plot', default=os.path.join(ROOT, 'results', 'rehan', 'cnn_training.png'))
    ap.add_argument('--epochs', type=int, default=30); ap.add_argument('--patience', type=int, default=5)
    ap.add_argument('--bs', type=int, default=32); ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    Xtr, ytr, _ = load_split(a.train); Xva, yva, _ = load_split(a.val)
    mean, std = band_stats(Xtr); Xtr, Xva = normalise(Xtr, mean, std), normalise(Xva, mean, std)
    cfg = dict(n_classes=3, dropout=0.3, widths=(16, 32, 64))
    net = AudioCNN(**cfg); opt = torch.optim.Adam(net.parameters(), lr=a.lr); lossf = nn.CrossEntropyLoss()
    print('parameters:', sum(p.numel() for p in net.parameters()))
    H = {k: [] for k in ('tl', 'ta', 'vl', 'va')}; best, bad = 1e9, 0
    for ep in range(1, a.epochs + 1):
        tl, ta = run(net, Xtr, ytr, lossf, opt, a.bs); vl, va = run(net, Xva, yva, lossf)
        for k, v in zip(H, (tl, ta, vl, va)): H[k].append(v)
        print(f'epoch {ep:2d} train {tl:.4f}/{ta:.3f}  val {vl:.4f}/{va:.3f}')
        if vl < best:
            best, bad = vl, 0; os.makedirs(os.path.dirname(a.out), exist_ok=True)
            torch.save({'state_dict': net.state_dict(), 'mean': mean, 'std': std, 'classes': CLASSES, 'config': cfg}, a.out)
        else:
            bad += 1
            if bad >= a.patience: print('early stop'); break
    os.makedirs(os.path.dirname(a.plot), exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(H['tl'], label='train'); ax[0].plot(H['vl'], label='val'); ax[0].set(title='Loss', xlabel='epoch'); ax[0].legend()
    ax[1].plot(H['ta'], label='train'); ax[1].plot(H['va'], label='val'); ax[1].set(title='Accuracy', xlabel='epoch'); ax[1].legend()
    fig.tight_layout(); fig.savefig(a.plot, dpi=150)
    print(f'best val loss {best:.4f} -> {a.out}')


if __name__ == '__main__':
    main()
