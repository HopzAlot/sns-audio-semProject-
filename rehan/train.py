"""Train the CNN. Usage: python train.py [--feat ../data/features] [--out ../models/cnn_model.pt] [--epochs 40]"""
import argparse, os, sys
import numpy as np, torch, torch.nn as nn
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from data import load_split
from model import AudioCNN


def acc(net, X, y):
    net.eval()
    with torch.no_grad():
        return (net(torch.from_numpy(X)).argmax(1).numpy() == y).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat", default=os.path.join(HERE, "..", "data", "features"))
    ap.add_argument("--train", default="train.mat"); ap.add_argument("--val", default="val.mat")
    ap.add_argument("--out", default=os.path.join(HERE, "..", "models", "cnn_model.pt"))
    ap.add_argument("--epochs", type=int, default=40); ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--bs", type=int, default=32); ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    Xtr, ytr, _ = load_split(os.path.join(a.feat, a.train))
    Xva, yva, _ = load_split(os.path.join(a.feat, a.val))
    mean, std = float(Xtr.mean()), float(Xtr.std() + 1e-8)
    Xtr, Xva = (Xtr - mean) / std, (Xva - mean) / std
    net = AudioCNN(); opt = torch.optim.Adam(net.parameters(), lr=a.lr); lossf = nn.CrossEntropyLoss()
    best, bad = -1, 0
    for ep in range(1, a.epochs + 1):
        net.train(); perm = np.random.permutation(len(Xtr)); tot = 0
        for i in range(0, len(perm), a.bs):
            idx = perm[i:i + a.bs]
            opt.zero_grad()
            loss = lossf(net(torch.from_numpy(Xtr[idx])), torch.from_numpy(ytr[idx]))
            loss.backward(); opt.step(); tot += loss.item() * len(idx)
        va = acc(net, Xva, yva)
        print(f"epoch {ep:2d} loss {tot/len(Xtr):.4f} val_acc {va:.4f}")
        if va > best:
            best, bad = va, 0
            os.makedirs(os.path.dirname(a.out), exist_ok=True)
            torch.save({"state_dict": net.state_dict(), "mean": mean, "std": std}, a.out)
        else:
            bad += 1
            if bad >= a.patience: print("early stop"); break
    print(f"best val_acc {best:.4f} -> {a.out}")


if __name__ == "__main__":
    main()
