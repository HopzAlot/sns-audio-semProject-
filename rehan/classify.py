"""CLI used by Shammas's classify_batch.m.
python classify.py --in specs.mat --out preds.csv [--model ../models/cnn_model.pt] [--dummy]
Output CSV header: idx,label,p_speech,p_music,p_noise   (idx 1-based, label 1=speech 2=music 3=noise)"""
import argparse, csv, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from data import load_specs


def predict(X, model_path):
    import torch
    from model import AudioCNN
    ck = torch.load(model_path, map_location="cpu", weights_only=False)
    net = AudioCNN(); net.load_state_dict(ck["state_dict"]); net.eval()
    x = torch.from_numpy((X - ck["mean"]) / ck["std"])
    out = []
    with torch.no_grad():
        for i in range(0, len(x), 256):
            out.append(torch.softmax(net(x[i:i + 256]), 1).numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=os.path.join(HERE, "..", "models", "cnn_model.pt"))
    ap.add_argument("--dummy", action="store_true", help="fixed fake scores, no model needed")
    a = ap.parse_args()
    X = load_specs(a.inp)
    if a.dummy:
        P = np.tile([0.6, 0.3, 0.1], (len(X), 1))
    else:
        P = predict(X, a.model)
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["idx", "label", "p_speech", "p_music", "p_noise"])
        for i, p in enumerate(P, 1):
            w.writerow([i, int(p.argmax()) + 1, *[f"{v:.6f}" for v in p]])
    print(f"wrote {len(P)} predictions to {a.out}")


if __name__ == "__main__":
    main()
