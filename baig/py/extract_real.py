"""extract_real.py - pull real source recordings into data/raw/{speech,music,noise}/

Three internet sources (downloaded to tmp/dl/ first):
  noise   : DynamicSuperb/EnvironmentalSoundClassification_UrbanSound8K-UrbanNoises
            (UrbanSound8K noise classes; audio in `audio` dict, 48 kHz 32-bit stereo)
  music   : marsyas/gtzan  ->  genres.tar.gz  (GTZAN 30 s music recordings)
  speech  : voidful/librispeech_unit_speech
            (LibriSpeech clean read speech; 16 kHz mono, 10 utterances/row)

Each source recording is saved as data/raw/<class>/<tag>.wav (16 kHz mono,
16-bit PCM) so MATLAB's audioread and the whole pipeline consume them
unchanged. make_dataset.py then cuts 2 s clips and does the recording-level
70/15/15 split.

Usage:
    python baig/py/extract_real.py            # whatever is complete in tmp/dl
    python baig/py/extract_real.py --speech   # only speech, etc.
"""
import argparse, os, sys, io, wave, tarfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, HERE)
import sns_baig
from scipy.io.wavfile import write as write_wav

DL_DIR = os.path.join(ROOT, 'tmp', 'dl')
RAW_DIR = os.path.join(ROOT, 'data', 'raw')


def _decode_wav_bytes(buf):
    """wav bytes -> (float64 mono, fs). Handles 8/16/24/32-bit, any channels."""
    with wave.open(io.BytesIO(buf)) as w:
        fs = w.getframerate()
        ch = w.getnchannels()
        sw = w.getsampwidth()
        n = w.getnframes()
        raw = w.readframes(n)
    if sw == 1:
        x = np.frombuffer(raw, dtype=np.uint8).astype(np.float64) / 128.0 - 1.0
    elif sw == 2:
        x = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0
    elif sw == 3:                          # 24-bit integer
        x = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        x = x[:, 0] | (x[:, 1] << 8) | (x[:, 2] << 16)
        x = np.where(x > 0x7FFFFF, x - 0x1000000, x)
        x = x.astype(np.float64) / 8388608.0
    elif sw == 4:                          # 32-bit float or int
        f = np.frombuffer(raw, dtype=np.float32)
        if np.nanmax(np.abs(f)) <= 1.5:    # float32 PCM
            x = f.astype(np.float64)
        else:                              # int32 PCM
            x = np.frombuffer(raw, dtype=np.int32).astype(np.float64) / 2147483648.0
    else:
        raise ValueError(f'unsupported sample width {sw}')
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    return x, fs


def _to_16k(x, fs):
    if fs == 16000:
        return x
    return sns_baig._resample_poly(x, 16000, fs)


def _save_wav(path, x, fs=16000):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    x = np.clip(x / (np.max(np.abs(x)) + 1e-9), -1, 1)
    write_wav(path, fs, (x * 32767).astype(np.int16))   # scipy: (file, rate, data)


# ------------------------------------------------------------ noise (US8K)
def extract_noise(parquet_path, out_dir, max_clips=500):
    import pyarrow.parquet as pq
    tbl = pq.read_table(parquet_path)
    rows = tbl.to_pylist()
    n = 0
    for i, row in enumerate(rows):
        if n >= max_clips:
            break
        lab = str(row.get('label', '')).replace(' ', '_')
        if lab in ('street_music', 'children_playing', 'children_playing_'):
            continue                          # brief: exclude these two
        audio = row.get('audio')
        if isinstance(audio, dict):
            buf = audio.get('bytes') or audio.get('array')
        else:
            buf = audio
        if not buf:
            continue
        try:
            x, fs = _decode_wav_bytes(buf)
        except Exception:
            continue
        if len(x) < 16000:                   # need >= 1 s
            continue
        x = _to_16k(x, fs)
        _save_wav(os.path.join(out_dir, 'noise', f'us8k_{lab}_{i:05d}.wav'), x)
        n += 1
    print(f'  noise: {n} US8K clips -> {os.path.join(out_dir, "noise")}/')
    return n


# ------------------------------------------------------------ music (GTZAN)
def extract_music(tar_path, out_dir, max_rec=70):
    n = 0
    with tarfile.open(tar_path) as tf:
        for m in tf.getmembers():
            if not m.name.lower().endswith('.wav') or n >= max_rec:
                continue
            f = tf.extractfile(m)
            if f is None:
                continue
            try:
                x, fs = _decode_wav_bytes(f.read())
            except Exception:
                continue
            if len(x) < 3 * fs:               # need >= 3 s
                continue
            x = _to_16k(x, fs)
            genre = os.path.basename(os.path.dirname(m.name))
            stem = os.path.splitext(os.path.basename(m.name))[0]
            _save_wav(os.path.join(out_dir, 'music', f'gtzan_{genre}_{stem}.wav'), x)
            n += 1
    print(f'  music: {n} GTZAN recordings -> {os.path.join(out_dir, "music")}/')
    return n


# ------------------------------------------------------------ speech (LibriSpeech)
def extract_speech(parquet_path, out_dir, max_clips=500):
    import pyarrow.parquet as pq
    tbl = pq.read_table(parquet_path)
    audio_cols = [c for c in tbl.column_names if c.startswith('audio_')]
    n = 0
    for i, row in enumerate(tbl.to_pylist()):
        if n >= max_clips:
            break
        for col in audio_cols:
            if n >= max_clips:
                break
            buf = row.get(col)
            if isinstance(buf, dict):
                buf = buf.get('bytes') or buf.get('array')
            if not buf:
                continue
            try:
                x, fs = _decode_wav_bytes(buf)
            except Exception:
                continue
            if len(x) < 2 * fs:               # keep recordings >= 2 s (1 clip)
                continue
            x = _to_16k(x, fs)
            spk = row.get('speaker_id', 'spk')
            _save_wav(os.path.join(out_dir, 'speech', f'libri_{spk}_{n:05d}.wav'), x)
            n += 1
    print(f'  speech: {n} LibriSpeech recordings -> {os.path.join(out_dir, "speech")}/')
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=RAW_DIR)
    ap.add_argument('--noise', action='store_true')
    ap.add_argument('--music', action='store_true')
    ap.add_argument('--speech', action='store_true')
    a = ap.parse_args()
    want = [k for k in ('noise', 'music', 'speech') if getattr(a, k)] or \
           ['noise', 'music', 'speech']

    caps = {'noise': dict(max_clips=500),
            'music': dict(max_rec=70),
            'speech': dict(max_clips=500)}
    fns = {'noise': extract_noise, 'music': extract_music, 'speech': extract_speech}
    for kind in want:
        src = {'noise': os.path.join(DL_DIR, 'us8k_noise.parquet'),
               'music': os.path.join(DL_DIR, 'gtzan_genres.tar.gz'),
               'speech': os.path.join(DL_DIR, 'librispeech_test0.parquet')}[kind]
        if not os.path.exists(src):
            print(f'  [skip] {kind}: {os.path.basename(src)} not found (still downloading?)')
            continue
        print(f'extracting {kind} ...')
        fns[kind](src, a.out, **caps[kind])
    print('next: python baig/py/make_dataset.py')
    return 0


if __name__ == '__main__':
    sys.exit(main())
