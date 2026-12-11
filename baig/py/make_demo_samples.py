"""make_demo_samples.py - copy 2 wavs per class into demo/samples/.

Prefers real clips in data/clips/ (from OneDrive); falls back to the
procedural generators in synthetic_audio.py if there is nothing real.
Shammas's demo/run_demo.m plays these six files.

Usage:
    python baig/py/make_demo_samples.py
"""
import argparse, os, sys, shutil
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, HERE)
import sns_baig
from synthetic_audio import gen_clip


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=ROOT)
    ap.add_argument('--clips', default=os.path.join(ROOT, 'data', 'clips'))
    ap.add_argument('--out', default=os.path.join(ROOT, 'demo', 'samples'))
    ap.add_argument('--seed', type=int, default=42)
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    n = 0
    for cls in sns_baig.CLASSES:
        d = os.path.join(a.out, cls)
        os.makedirs(d, exist_ok=True)
        real = []
        cdir = os.path.join(a.clips, 'val', cls)
        if os.path.isdir(cdir):
            real = sorted(f for f in os.listdir(cdir) if f.lower().endswith('.wav'))
        for i in range(2):
            dst = os.path.join(d, f'{cls}_{i+1}.wav')
            if real and i < len(real):
                shutil.copyfile(os.path.join(cdir, real[i]), dst)
            else:
                # synthesise on the fly; write via the same wav writer
                sys.path.insert(0, HERE)
                from make_dataset import _write_wav
                _write_wav(dst, gen_clip(cls, rng))
            n += 1
            print(f'  {dst}')
    print(f'{n} demo samples in {a.out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
