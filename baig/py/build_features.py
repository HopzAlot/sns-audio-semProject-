"""build_features.py - build data/features/{train,val,test}.mat

Python mirror of baig/build_features.m. Reads data/clips/{train,val,test}/
{speech,music,noise}/*.wav, preprocesses, extracts the 64x198 log-mel
spectrogram + 45-dim summary vector, and writes one -v7-equivalent .mat per
split in the exact README sec 4.2 layout (no categorical/string/tables).

Training split gets one augmented copy per clip (brief: train only); pitch
augmentation applies to speech/music only.

Usage:
    python baig/py/build_features.py                 # use data/clips
    python baig/py/build_features.py --clips data/clips --out data/features
    python baig/py/build_features.py --augment        # force augmentation on
                                                       # all splits (not default)

The output .mat files are what Rehan's train.py / evaluate.py / classify.py
read. After running, hand data/features/ to the shared OneDrive.
"""
import argparse, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, HERE)
import sns_baig


def load_wav(path):
    import wave
    with wave.open(path, 'rb') as w:
        sr = w.getframerate(); n = w.getnframes()
        data = np.frombuffer(w.readframes(n), dtype=np.int16)
    return data.astype(np.float64) / 32768.0, sr


def build_split(clips_root, out_path, split, augment_this_split, seed):
    rng = np.random.default_rng(seed + hash(split) % 1000)
    cls_root = os.path.join(clips_root, split)
    X, y, F, files = [], [], [], []
    kind_cycle = ['gain', 'timeshift', 'noise', 'pitch', 'stretch']
    for k, cls in enumerate(sns_baig.CLASSES, start=1):
        cdir = os.path.join(cls_root, cls)
        if not os.path.isdir(cdir):
            print(f'  [warn] no {split}/{cls} dir, skipping'); continue
        wavs = sorted(f for f in os.listdir(cdir) if f.lower().endswith('.wav'))
        for i, name in enumerate(wavs):
            raw, sr = load_wav(os.path.join(cdir, name))
            x = sns_baig.preprocess(raw, sr)
            X.append(sns_baig.extract_logmel(x))
            y.append(np.uint8(k))
            F.append(sns_baig.extract_features(x)['vec'])
            files.append(f'{split}/{cls}/{name}')
            if augment_this_split:
                kind = kind_cycle[i % len(kind_cycle)]
                if cls == 'noise' and kind == 'pitch':
                    kind = kind_cycle[i % len(kind_cycle) - 1]  # drop pitch for noise
                xa = sns_baig.augment(x, kind, rng)
                X.append(sns_baig.extract_logmel(xa))
                y.append(np.uint8(k))
                F.append(sns_baig.extract_features(xa)['vec'])
                files.append(f'{split}/{cls}/{name}_aug')
            if (i + 1) % 50 == 0:
                print(f'  {split}/{cls} {i+1}/{len(wavs)}')
    print(f'  {split}: {len(y)} clips '
          f'(speech {sum(1 for v in y if v == 1)}, '
          f'music {sum(1 for v in y if v == 2)}, '
          f'noise {sum(1 for v in y if v == 3)})')
    payload = sns_baig.pack_split(X, y, F, files)
    sns_baig.save_split(out_path, payload)
    print(f'  wrote {out_path}  X={payload["X"].shape}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=ROOT)
    ap.add_argument('--clips', default=os.path.join(ROOT, 'data', 'clips'))
    ap.add_argument('--out', default=os.path.join(ROOT, 'data', 'features'))
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--no-augment', action='store_true',
                    help='skip the augmented training copies')
    a = ap.parse_args()

    if not os.path.isdir(a.clips):
        raise SystemExit(f'no clips dir at {a.clips}; run make_dataset.py first')

    for split in ('train', 'val', 'test'):
        aug = (split == 'train') and not a.no_augment
        t0 = time.time()
        build_split(a.clips, os.path.join(a.out, f'{split}.mat'),
                    split, aug, a.seed)
        print(f'  {split} done in {time.time()-t0:.1f}s')
    print('all feature files written; sync data/features/ to OneDrive')
    return 0


if __name__ == '__main__':
    sys.exit(main())
