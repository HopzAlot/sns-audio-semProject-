"""python rehan/classify.py --in <specs.mat> --out <preds.csv> [--model models/cnn_model.pt] [--dummy]
CSV header: idx,label,p_speech,p_music,p_noise  (idx 1-based, label = speech|music|noise)"""
import argparse, csv, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from sns_cnn.config import CLASSES
from sns_cnn.data import load_specs, normalise


def predict(X, model_path, bs=256):
    import torch
    from sns_cnn.model import AudioCNN
    ck = torch.load(model_path, map_location='cpu', weights_only=False)
    net = AudioCNN(**ck.get('config', {})); net.load_state_dict(ck['state_dict']); net.eval()
    x = torch.from_numpy(normalise(X, ck['mean'], ck['std']))
    with torch.no_grad():
        return np.concatenate([torch.softmax(net(x[i:i + bs]), 1).numpy() for i in range(0, len(x), bs)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--in', dest='inp', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--model', default=os.path.join(HERE, '..', 'models', 'cnn_model.pt'))
    ap.add_argument('--dummy', action='store_true', help='fixed fake scores, no model needed')
    a = ap.parse_args()
    try:
        X = load_specs(a.inp)
        P = np.tile([0.6, 0.3, 0.1], (len(X), 1)) if a.dummy else predict(X, a.model)
        with open(a.out, 'w', newline='') as f:
            w = csv.writer(f); w.writerow(['idx', 'label', 'p_speech', 'p_music', 'p_noise'])
            for i, p in enumerate(P, 1):
                w.writerow([i, CLASSES[int(p.argmax())], *[f'{v:.6f}' for v in p]])
    except Exception as e:
        print(f'classify.py error: {e}', file=sys.stderr); sys.exit(1)
    print(f'wrote {len(P)} predictions to {a.out}')


if __name__ == '__main__':
    main()
