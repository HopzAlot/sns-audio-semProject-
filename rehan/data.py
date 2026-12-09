"""Load feature .mat files written by MATLAB (-v7) into numpy arrays."""
import numpy as np
from scipy.io import loadmat


def load_specs(path):
    """Return X as float32 (N,1,64,198) from a .mat with variable X (64x198[x1][xN])."""
    X = np.asarray(loadmat(path)["X"], dtype=np.float32)
    if X.ndim == 2:            # single clip, MATLAB dropped trailing dims
        X = X[:, :, None, None]
    elif X.ndim == 3:          # 64x198xN
        X = X[:, :, None, :]
    return X.transpose(3, 2, 0, 1)


def load_split(path):
    d = loadmat(path)
    X = load_specs(path)
    y = np.asarray(d["y"]).ravel().astype(np.int64) - 1
    return X, y, d
