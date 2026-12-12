"""Load MATLAB feature files."""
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
