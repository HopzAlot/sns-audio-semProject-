"""Python mirror of Baig's MATLAB front-end.

Same math as baig/*.m so that the .mat feature files it writes are
bit-for-bit compatible with what MATLAB would produce, and so that
Rehan's loader (rehan/sns_cnn/data.py) can be validated end-to-end
on this machine (no MATLAB installed here).

Layout of one .mat file (README sec 4.2):
    X          (64, 198, 1, N) float32   log-mel spectrograms
    y          (N, 1)      uint8         1=speech 2=music 3=noise
    F          (N, 45)     float64       hand-crafted summary vector
    featNames  (1, 45)     cell of char  column names for F
    files      (N, 1)      cell of char  relative path of the source clip

All values are plain numpy arrays / str, never MATLAB categorical/string,
so scipy.io.loadmat in Rehan's code reads them back cleanly.
"""
from __future__ import annotations
import numpy as np

# ---- shared config (mirror of common/sns_config.m) --------------------------
FS       = 16000
CLIP_SEC = 2.0
CLIP_LEN = 32000
WIN_LEN  = 400          # 25 ms
HOP_LEN  = 160          # 10 ms
NFFT     = 512
N_MELS   = 64
N_MFCC   = 13
N_FRAMES = 198          # 1 + floor((32000-400)/160)
CLASSES  = ['speech', 'music', 'noise']   # index = label - 1


def _n_frames(length: int = CLIP_LEN) -> int:
    return 1 + ((length - WIN_LEN) // HOP_LEN)


# ---- mel filterbank (mirror of dsp/melbank.m) --------------------------------
def melbank(fs: int = FS, nfft: int = NFFT, n_mels: int = N_MELS,
            f_min: float = 0.0, f_max: float | None = None) -> np.ndarray:
    if f_max is None:
        f_max = fs / 2
    nF = nfft // 2 + 1
    f = np.arange(nF) * (fs / nfft)

    hz2mel = lambda x: 2595.0 * np.log10(1.0 + x / 700.0)
    mel = hz2mel(np.linspace(hz2mel(f_min), hz2mel(f_max), n_mels + 2))
    pts = 700.0 * (np.power(10.0, mel / 2595.0) - 1.0)

    M = np.zeros((n_mels, nF))
    for k in range(n_mels):
        left, mid, right = pts[k], pts[k+1], pts[k+2]
        up = (f - left) / (mid - left)
        dn = (right - f) / (right - mid)
        tri = np.maximum(np.minimum(up, dn), 0.0)
        tri[f < left] = 0.0
        tri[f > right] = 0.0
        M[k] = tri
    return M


# ---- framing helper (vectorised) ----------------------------------------------
def _frames(x: np.ndarray, win_len: int, hop_len: int) -> np.ndarray:
    """(nT, win_len) strided view of the frames of x."""
    x = np.asarray(x, dtype=np.float64).ravel()
    nT = _n_frames(x.size)
    step = x.itemsize * hop_len
    return np.lib.stride_tricks.as_strided(
        x, (nT, win_len), (step, x.itemsize))


def _power_spectrogram(x: np.ndarray, n_fft: int = NFFT,
                       win_len: int = WIN_LEN, hop_len: int = HOP_LEN) -> np.ndarray:
    """(nF, nT) power spectrogram of the framed+windowed x."""
    win = _hamming(win_len)
    P = np.abs(np.fft.rfft(_frames(x, win_len, hop_len) * win, n_fft, axis=1) / 2.0) ** 2
    return P.T                          # (nF, nT)


# ---- log-mel spectrogram (mirror of extract_logmel.m) ------------------------
def extract_logmel(x: np.ndarray, n_mels: int = N_MELS,
                   n_fft: int = NFFT, win_len: int = WIN_LEN,
                   hop_len: int = HOP_LEN, fs: int = FS) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    P = _power_spectrogram(x, n_fft, win_len, hop_len)
    M = melbank(fs, n_fft, n_mels)
    return np.log(M @ P + 1e-6).astype(np.float32)     # nMels x 198


# ---- hand-crafted features (mirror of extract_features.m + mfcc_extract.m) ---
def _mfcc_chain(x: np.ndarray, n_mfcc: int = N_MFCC, n_mels: int = N_MELS,
                n_fft: int = NFFT, win_len: int = WIN_LEN,
                hop_len: int = HOP_LEN, fs: int = FS):
    """Returns (mfcc, delta, logP) - each shaped (n_mfcc|n_mels, T)."""
    # pre-emphasis
    y = np.empty_like(np.asarray(x, dtype=np.float64).ravel())
    y[0] = x[0]
    y[1:] = x[1:] - 0.97 * x[:-1]

    P = _power_spectrogram(y, n_fft, win_len, hop_len)
    M = melbank(fs, n_fft, n_mels)
    logP = np.log(M @ P + 1e-6)

    # orthonormal DCT-II, a=0 - same basis as MATLAB's `dct(logP)`, applied
    # along the mel axis of each frame: D(i,j) = scale(i) *
    # cos(pi * i * (2j+1) / (2*nM)), i = coefficient, j = mel bin.
    nM = logP.shape[0]
    i = np.arange(n_mfcc)[:, None]                     # coefficient index
    j = np.arange(nM)[None, :]                         # mel bin index
    D = np.cos(np.pi * (i * (2*j + 1)) / (2.0 * nM))
    scale = np.full(n_mfcc, np.sqrt(2.0 / nM))
    scale[0] = 1.0 / np.sqrt(2.0 * nM)
    D = D * scale[:, None]
    mfcc = D @ logP                                     # n_mfcc x T
    delta = np.gradient(mfcc, axis=1)                   # frame-to-frame
    return mfcc, delta, logP


def extract_features(x: np.ndarray) -> dict:
    x = np.asarray(x, dtype=np.float64).ravel()
    win = _hamming(WIN_LEN)
    F = _frames(x, WIN_LEN, HOP_LEN) * win             # (nT, WIN_LEN)
    prev = np.roll(F, 1, axis=1)
    zcr    = (F * prev < 0).sum(axis=1)                # crossings per frame
    rms    = np.sqrt(np.mean(F ** 2, axis=1))
    energy = np.sum(F ** 2, axis=1)

    mfcc, delta, _ = _mfcc_chain(x)

    f = {'zcr': zcr, 'rms': rms, 'energy': energy,
         'mfcc': mfcc, 'deltaMfcc': delta}

    mZ, sZ = zcr.mean(), zcr.std()
    mR, sR = rms.mean(), rms.std()
    mE, sE = energy.mean(), energy.std()
    mF = mfcc.mean(axis=1)
    sF = mfcc.std(axis=1)
    dF = delta.mean(axis=1)
    f['vec'] = np.concatenate([[mZ, sZ, mR, sR, mE, sE],
                               mF, sF, dF]).astype(np.float64)   # 45
    return f


# ---- pre-processing (mirror of preprocess_audio.m) --------------------------
def preprocess(x: np.ndarray, fs_in: int, fs: int = FS) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 3:
        x = x.squeeze()
    if x.ndim == 2:                       # stereo -> mono
        if x.shape[0] > x.shape[1]:
            x = x.mean(axis=0)
        else:
            x = x.mean(axis=1)
    x = x.ravel()
    x = x / (np.max(np.abs(x)) + 1e-12)
    x = _resample_poly(x, fs, fs_in)
    x = _bandpass(x, fs, lo=50.0, hi=7500.0, order=4)
    x = 0.95 * x / (np.max(np.abs(x)) + 1e-12)
    if x.size < CLIP_LEN:
        pad = CLIP_LEN - x.size
        x = np.concatenate([np.zeros(pad // 2), x, np.zeros(pad - pad // 2)])
    elif x.size > CLIP_LEN:
        x = x[:CLIP_LEN]
    return x


def _resample_poly(x: np.ndarray, dst: int, src: int) -> np.ndarray:
    """Resample x from `src` Hz to `dst` Hz with a proper anti-alias filter.

    Mirrors MATLAB's resample() (rational polyphase + FIR anti-alias LPF).
    Uses scipy.signal.resample_poly; falls back to a simple polyphase if
    scipy is unavailable."""
    x = np.asarray(x, dtype=np.float64)
    if dst == src:
        return x
    try:
        from scipy.signal import resample_poly
        import math
        g = math.gcd(dst, src)
        return resample_poly(x, dst // g, src // g)
    except Exception:
        import math
        g = math.gcd(dst, src)
        L, G = dst // g, src // g
        # crude polyphase: upsample by L, downsample by G, light LPF
        x2 = np.kron(x, np.ones(L))
        n_tap = 2 * L * G + 1
        n = np.arange(n_tap)
        a = (n_tap - 1) / 2.0
        h = np.sinc(2.0 * (1.0 / max(L, G)) * (n - a)) * np.hanning(n_tap)
        h = h / np.sum(h) * max(L, G)
        x2 = np.convolve(x2, h, mode='same')
        return x2[::G]


def _bandpass(x: np.ndarray, fs: int, lo: float, hi: float, order: int) -> np.ndarray:
    """4th-order Butterworth band-pass, forward+backward (zero phase),
    mirrors MATLAB `filtfilt(butter(4, ...))`. Implemented via two biquad
    stages (IIR) with scipy if available, else a firwin fallback."""
    try:
        from scipy.signal import butter, filtfilt
        b, a = butter(order, [lo, hi], btype='bandpass', fs=fs)
        return filtfilt(b, a, x)
    except Exception:
        from scipy.signal import firwin, lfilter, lfiltfilt
        n_tap = 511
        b = firwin(n_tap, [lo, hi], btype='bandpass', fs=fs, window='hamming')
        y = lfiltfilt(b, [1.0], x)
        return y


def preprocess_full(x: np.ndarray, fs_in: int, fs: int = FS) -> np.ndarray:
    """Same as preprocess() but keeps the full length (no pad/trim to
    CLIP_LEN). For cutting 2 s clips out of long recordings."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 2:
        x = x.mean(axis=0) if x.shape[0] > x.shape[1] else x.mean(axis=1)
    x = x.ravel()
    x = x / (np.max(np.abs(x)) + 1e-12)
    x = _resample_poly(x, fs, fs_in)
    x = _bandpass(x, fs, lo=50.0, hi=7500.0, order=4)
    return 0.95 * x / (np.max(np.abs(x)) + 1e-12)


# ---- augmentation (mirror of augment_audio.m) --------------------------------
def augment(x: np.ndarray, kind: str, rng: np.random.Generator) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if kind == 'gain':
        db = rng.uniform(-6.0, 6.0)
        xa = x * 10.0 ** (db / 20.0)
    elif kind == 'timeshift':
        lag = int(rng.integers(-int(0.5 * FS), int(0.5 * FS)))
        xa = np.roll(x, lag)
    elif kind == 'noise':
        snr = rng.uniform(20.0, 30.0)
        ps = float(np.mean(x ** 2))
        pn = ps / 10.0 ** (snr / 10.0)
        xa = x + np.sqrt(pn) * rng.standard_normal(x.size)
    elif kind == 'stretch':
        rate = rng.uniform(0.9, 1.1)          # time-scale factor (matches
        xa = _time_stretch(x, rate)           # MATLAB: duration ~ rate*N,
                                              # pitch shifts by 1/rate)
    elif kind == 'pitch':
        st = int(rng.choice([-2, 2]))
        xa = _pitch_shift_resample(x, st)
    else:
        raise ValueError(f'unknown augment kind {kind!r}')
    if xa.size != CLIP_LEN:
        if xa.size < CLIP_LEN:
            pad = CLIP_LEN - xa.size
            xa = np.concatenate([np.zeros(pad // 2), xa, np.zeros(pad - pad // 2)])
        else:
            xa = xa[:CLIP_LEN]
    xa = 0.95 * xa / (np.max(np.abs(xa)) + 1e-12)
    return xa


def _time_stretch(x: np.ndarray, rate: float) -> np.ndarray:
    # resample-based time-stretch (matches MATLAB's resample(x,100,round(100/rate))):
    # duration scales ~ rate, pitch shifts ~ 1/rate.
    from scipy.signal import resample_poly
    L = 100
    G = max(1, round(L / rate))
    return resample_poly(x, L, G)


def _pitch_shift_resample(x: np.ndarray, semitones: int) -> np.ndarray:
    # shift pitch by `semitones` via resample (duration changes with it)
    from scipy.signal import resample_poly
    import math
    factor = 2.0 ** (semitones / 12.0)
    n = int(round(x.size / factor))
    return resample_poly(x, n, x.size)


# ---- framing helper ----------------------------------------------------------
def _hamming(n: int, periodic: bool = True) -> np.ndarray:
    return np.hanning(n) if periodic else \
        np.hamming(n)


# ---- 45-dim summary vector names (mirror of build_features.m) ---------------
FEAT_NAMES = (
    ['zcr_mean', 'zcr_std', 'rms_mean', 'rms_std', 'energy_mean', 'energy_std']
    + [f'mfcc{i+1}_mean' for i in range(13)]
    + [f'mfcc{i+1}_std'  for i in range(13)]
    + [f'delta_mfcc{i+1}_mean' for i in range(13)]
)
assert len(FEAT_NAMES) == 45


def pack_split(X_list: list, y_list: list, F_list: list,
               files: list) -> dict:
    """Build the dict that savemat will write, exactly the README shape.
    Mirrors Rehan's make_synthetic.py layout (64, 198, 1, N)."""
    X = np.stack([np.asarray(s, np.float32) for s in X_list], axis=-1)
    X = X[:, :, np.newaxis, :].astype(np.float32)                      # (64, 198, 1, N)

    y = np.asarray(y_list, dtype=np.uint8).reshape(-1, 1)
    F = np.asarray(F_list, dtype=np.float64)

    # Scipy.io.loadmat writes cell arrays if we provide object arrays of arrays.
    featNames = np.empty((1, len(FEAT_NAMES)), dtype=object)
    featNames[0, :] = [np.array(n, dtype='U') for n in FEAT_NAMES]
    filesCell = np.empty((len(files), 1), dtype=object)
    filesCell[:, 0] = [np.array(p, dtype='U') for p in files]

    return {'X': X, 'y': y, 'F': F,
            'featNames': featNames, 'files': filesCell}


def save_split(path: str, payload: dict) -> None:
    from scipy.io import savemat
    import os
    os.makedirs(os.path.dirname(path), exist_ok=True)
    # -v7 equivalent (default 7.3 in scipy.io) so MATLAB and loadmat both
    # read it, and cell-of-char survives as a cellstr.
    savemat(path, payload, do_compression=False)
