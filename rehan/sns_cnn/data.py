"""Load MATLAB feature files and normalise per mel band with training-set stats."""
import numpy as np
from scipy.io import loadmat


def load_specs(path):
    """X from a .mat -> float32 (N,1,64,198). Handles MATLAB dropping trailing singleton dims."""
    X = np.asarray(loadmat(path)['X'], dtype=np.float32)
    if X.ndim == 2:
        X = X[:, :, None, None]
    elif X.ndim == 3:
        X = X[:, :, None, :]
    return X.transpose(3, 2, 0, 1)


def load_split(path):
    """-> X (N,1,64,198) float32, y (N,) int64 in 0..2, raw dict."""
    d = loadmat(path)
    return load_specs(path), np.asarray(d['y']).ravel().astype(np.int64) - 1, d


def band_stats(X):
    """Per-mel-band mean/std over all clips and frames (training set only) -> (1,1,64,1) each."""
    return X.mean(axis=(0, 1, 3), keepdims=True)[None][0], X.std(axis=(0, 1, 3), keepdims=True) + 1e-6


def normalise(X, mean, std):
    return ((X - mean) / std).astype(np.float32)
