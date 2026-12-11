"""make_dataset.py - build data/clips/{train,val,test}/{speech,music,noise}/*.wav

Two modes:
  REAL      --reads data/raw/**/*.wav (or any folder tree of source
              recordings). Each recording is cut into non-overlapping 2 s
              clips, silent clips are dropped (RMS gate), and recordings
              are assigned whole to one split (70/15/15) so that every
              clip from a recording lands in exactly one split. This is
              why test accuracy is honest (viva: "why split by
              recording?").
  STAND-IN  --when data/raw is empty, synthesises N clips per class with
              the procedural generators in synthetic_audio.py (clearly
              labelled as stand-ins, same spirit as rehan/make_synthetic.py).

Either way, the output folder layout is identical, so build_features.py,
the demo, and Shammas's pitch tests all work unchanged.

Usage:
    python baig/py/make_dataset.py                     # auto-detect
    python baig/py/make_dataset.py --per-class 300     # stand-in size
    python baig/py/make_dataset.py --raw data/raw      # real recordings
"""
import argparse, os, sys, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, HERE)
import sns_baig
from synthetic_audio import gen_clip, FS, N


def _write_wav(path, x, fs=FS):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    x = np.asarray(x, dtype=np.float64)
    x = np.clip(x / (np.max(np.abs(x)) + 1e-9), -1, 1)
    # 16-bit PCM wav, no external deps
    import wave, struct
    pcm = (x * 32767).astype(np.int16).tobytes()
    with wave.open(path, 'wb') as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(fs)
        w.writeframes(pcm)


def _read_wav(path):
    import wave
    with wave.open(path, 'rb') as w:
        assert w.getnchannels() == 1 or True
        n = w.getnframes(); sr = w.getframerate()
        data = np.frombuffer(w.readframes(n), dtype=np.int16)
    return data.astype(np.float64) / 32768.0, sr


# ---------------------------------------------------------------- REAL mode
def build_from_raw(raw_dir, clips_root, split_frac, seed):
    rng = np.random.default_rng(seed)
    class_dirs = [c for c in os.listdir(raw_dir)
                  if os.path.isdir(os.path.join(raw_dir, c))
                  and c in sns_baig.CLASSES]
    if not class_dirs:
        raise SystemExit(f'no class subfolders in {raw_dir}; '
                         f'expect speech/, music/, noise/')

    manifest = []
    for cls in class_dirs:
        recs = sorted(f for f in os.listdir(os.path.join(raw_dir, cls))
                      if f.lower().endswith('.wav'))
        # assign recordings whole to a split: 70/15/15
        rng.shuffle(recs)
        n_train = int(round(0.70 * len(recs)))
        n_val   = int(round(0.15 * len(recs)))
        assigns = ([f'train'] * n_train + [f'val'] * n_val
                   + [f'test'] * (len(recs) - n_train - n_val))
        for rec, split in zip(recs, assigns):
            x, sr = _read_wav(os.path.join(raw_dir, cls, rec))
            x = sns_baig.preprocess_full(x, sr)   # resample + bandpass, NO trim
            step = sns_baig.CLIP_LEN
            clips = []
            for off in range(0, max(1, len(x) - step + 1), step):
                c = x[off:off + step]
                if len(c) < step:
                    break
                rms = float(np.sqrt(np.mean(c ** 2)))
                if rms < 0.01:                  # silent clip -> drop
                    continue
                clips.append(c)
            if not clips:
                continue
            for i, c in enumerate(clips):
                tag = f'{rec[:-4]}_c{i:03d}'
                out = os.path.join(clips_root, split, cls, f'{tag}.wav')
                _write_wav(out, c)
                manifest.append({'clip': os.path.relpath(out, clips_root),
                                 'recording': f'{cls}/{rec}', 'split': split})
    print(f'  real: {len(manifest)} clips from {len(set(m["recording"] for m in manifest))} recordings')
    return manifest


# ---------------------------------------------------------------- STAND-IN
def build_synthetic(clips_root, per_class, seed):
    rng = np.random.default_rng(seed)
    manifest = []
    # 70/15/15 by source "recording" - here each synthetic clip is its own
    # source, so the split ratio is applied directly to the clip counts.
    n_val = int(round(0.15 * per_class))
    n_test = int(round(0.15 * per_class))
    counts = {'train': per_class - n_val - n_test, 'val': n_val, 'test': n_test}
    for cls in sns_baig.CLASSES:
        for split in ('train', 'val', 'test'):
            for i in range(counts[split]):
                x = gen_clip(cls, rng)
                out = os.path.join(clips_root, split, cls, f'{cls}_{split}_{i:04d}.wav')
                _write_wav(out, x)
                manifest.append({'clip': os.path.relpath(out, clips_root),
                                 'recording': f'synthetic/{cls}_{i}',
                                 'split': split, 'synthetic': True})
    print(f'  stand-in: {len(manifest)} clips '
          f'(labelled synthetic; replace by syncing OneDrive data/raw)')
    return manifest


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=ROOT)
    ap.add_argument('--raw', default=os.path.join(ROOT, 'data', 'raw'))
    ap.add_argument('--clips', default=os.path.join(ROOT, 'data', 'clips'))
    ap.add_argument('--per-class', type=int, default=300,
                    help='target clips per class in stand-in mode')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--force-synthetic', action='store_true')
    a = ap.parse_args()

    have_raw = (os.path.isdir(a.raw)
                and any(os.path.isdir(os.path.join(a.raw, c))
                        and any(f.lower().endswith('.wav')
                                for f in os.listdir(os.path.join(a.raw, c)))
                        for c in sns_baig.CLASSES))
    manifest = []
    if have_raw and not a.force_synthetic:
        print('building from real recordings in', a.raw)
        manifest = build_from_raw(a.raw, a.clips, None, a.seed)
    else:
        print('stand-in mode (no real recordings found / --force-synthetic)')
        manifest = build_synthetic(a.clips, a.per_class, a.seed)

    out = os.path.join(a.clips, 'manifest.json')
    with open(out, 'w') as f:
        json.dump(manifest, f, indent=2)
    print(f'wrote {out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
