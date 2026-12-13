"""python rehan/train.py [--arch mlp|cnn] [--train a.mat b.mat ...] [--out models/mlp_model.pt]"""
import argparse, os, sys
import numpy as np
import numpy as np, torch, torch.nn as nn
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sns_cnn.config import CLASSES
from sns_cnn.data import load_split
from sns_cnn.model import MODELS


def run(net, X, y, lossf, opt=None, bs=32):
    net.train(opt is not None); tot = wsum = cor = 0
    idx = torch.randperm(len(X)) if opt else torch.arange(len(X))
    with torch.set_grad_enabled(opt is not None):
        for i in range(0, len(idx), bs):
            b = idx[i:i + bs]; out = net(X[b]); yb = y[b]
            loss = lossf(out, yb)
            if opt: opt.zero_grad(); loss.backward(); opt.step()
            w = lossf.weight[yb].sum().item()
            tot += loss.item() * w; wsum += w; cor += (out.argmax(1) == yb).sum().item()
    return tot / wsum, cor / len(X)


def main():
    ap = argparse.ArgumentParser()
    f = os.path.join(ROOT, 'data', 'features')
    ap.add_argument('--arch', choices=list(MODELS), default='mlp')
    ap.add_argument('--train', nargs='+', default=[os.path.join(f, 'train.mat')]); ap.add_argument('--val', default=os.path.join(f, 'val.mat'))
    ap.add_argument('--out', help='default models/<arch>_model.pt')
    ap.add_argument('--plot', help='default results/rehan/<arch>_training.png')
    ap.add_argument('--epochs', type=int, help='default 200 (mlp) / 30 (cnn)')
    ap.add_argument('--patience', type=int, help='default 20 (mlp) / 5 (cnn)')
    ap.add_argument('--bs', type=int, default=32); ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    a.out = a.out or os.path.join(ROOT, 'models', f'{a.arch}_model.pt')
    a.plot = a.plot or os.path.join(ROOT, 'results', 'rehan', f'{a.arch}_training.png')
    a.epochs = a.epochs or (200 if a.arch == 'mlp' else 30)
    a.patience = a.patience or (20 if a.arch == 'mlp' else 5)
    torch.manual_seed(a.seed)
    cls = MODELS[a.arch]
    parts = [load_split(p) for p in a.train]
    Xtr, ytr = (np.concatenate([p[i] for p in parts]) for i in (0, 1)); Xva, yva, _ = load_split(a.val)
    Xtr = cls.prepare(torch.from_numpy(Xtr)); Xva = cls.prepare(torch.from_numpy(Xva))
    ytr, yva = torch.from_numpy(ytr), torch.from_numpy(yva)
    # normalise with TRAINING-set statistics only: per feature (mlp) or per mel band (cnn)
    dims = (0,) if a.arch == 'mlp' else (0, 1, 3)
    mean = Xtr.mean(dim=dims, keepdim=True); std = Xtr.std(dim=dims, keepdim=True) + 1e-6
    Xtr, Xva = (Xtr - mean) / std, (Xva - mean) / std
    # noise has far fewer clips, so weight each class inversely to its count
    weight = len(ytr) / (3 * torch.bincount(ytr, minlength=3).float())
    net = cls(); opt = torch.optim.Adam(net.parameters(), lr=a.lr); lossf = nn.CrossEntropyLoss(weight=weight)
    print('parameters:', sum(p.numel() for p in net.parameters()))
    H = {k: [] for k in ('tl', 'ta', 'vl', 'va')}; best, bad = 1e9, 0
    for ep in range(1, a.epochs + 1):
        tl, ta = run(net, Xtr, ytr, lossf, opt, a.bs); vl, va = run(net, Xva, yva, lossf)
        for k, v in zip(H, (tl, ta, vl, va)): H[k].append(v)
        print(f'epoch {ep:3d} train {tl:.4f}/{ta:.3f}  val {vl:.4f}/{va:.3f}')
        if vl < best:
            best, bad = vl, 0; os.makedirs(os.path.dirname(a.out), exist_ok=True)
            torch.save({'arch': a.arch, 'state_dict': net.state_dict(), 'mean': mean, 'std': std, 'classes': CLASSES}, a.out)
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
