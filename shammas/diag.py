import os, sys, glob, wave, numpy as np
sys.path[:0] = ['rehan', 'baig/py', 'shammas']
import sns_baig, logmel_fit
from scipy.io import loadmat
from classify import predict
d = loadmat('data/features/test.mat')
fl = [str(np.ravel(a)[0]) for a in d['files'].ravel()]
y = d['y'].ravel() - 1
X = d['X'].transpose(3, 2, 0, 1)
print('stored test.mat:', X.shape, np.bincount(y))
print('stored acc:', (predict(X, 'models/mlp_model.pt').argmax(1) == y).mean())
M = []
for f in fl:
    w = wave.open('data/clips/' + f)
    raw = np.frombuffer(w.readframes(w.getnframes()), np.int16) / 32768.0
    M.append(logmel_fit.extract_logmel(sns_baig.preprocess(raw, w.getframerate())))
M = np.stack(M)[:, None]
print('max |mine - stored| over test:', np.abs(M - X).max(), ' mean:', np.abs(M - X).mean())
print('my acc:', (predict(M, 'models/mlp_model.pt').argmax(1) == y).mean())