"""apply_channel.py - AWGN / Rayleigh / Nakagami-m channel models (Shammas).

Fading models: y = h(t) * x(t) + n(t)
  h = block-fading envelope, unit mean power (E[h^2] = 1), constant over blocks of
      blockLen samples (20 ms) and linearly interpolated between blocks.
  n = white Gaussian noise; SNR is the AVERAGE SNR: signal power of x vs noise power.
"""
import os
import numpy as np

FS = 16000


def fading_gain(n, model, m=1.0, rng=None):
    """n i.i.d. fading envelope samples with E[h^2] = 1."""
    rng = rng or np.random.default_rng()
    if model == 'rayleigh':
        return np.abs((rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2))
    if model == 'nakagami':
        return np.sqrt(rng.gamma(shape=m, scale=1.0 / m, size=n))
    raise ValueError(model)


def apply_channel(x, model, snr_db, p=None, rng=None):
    """model: 'awgn' | 'rayleigh' | 'nakagami'.  p: dict with 'm' (Nakagami) and 'blockLen'."""
    p = p or {}
    rng = rng or np.random.default_rng()
    x = np.asarray(x, dtype=np.float64).ravel()
    n = x.size

    if model == 'awgn':
        y = x.copy()
    elif model in ('rayleigh', 'nakagami'):
        L = int(p.get('blockLen', 320))                 # 20 ms at 16 kHz
        nb = n // L + 2
        hb = fading_gain(nb, model, p.get('m', 1.0), rng)
        h = np.interp(np.arange(n), (np.arange(nb) + 0.5) * L, hb)
        y = h * x
    else:
        raise ValueError(f'unknown channel model {model!r}')

    if np.isfinite(snr_db):
        ps = np.mean(x ** 2)
        pn = ps / 10.0 ** (snr_db / 10.0)
        y = y + np.sqrt(pn) * rng.standard_normal(n)
    return y


if __name__ == '__main__':
    import math
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(0)
    os.makedirs('results/shammas', exist_ok=True)

    # 1) fading generator vs theoretical pdf
    r = np.linspace(0.001, 3, 400)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    h = fading_gain(200000, 'rayleigh', rng=rng)
    ax[0].hist(h, 100, density=True, alpha=.5, label='generated')
    ax[0].plot(r, 2 * r * np.exp(-r ** 2), 'r', label='theory')
    ax[0].set_title('Rayleigh envelope'); ax[0].legend()
    for m in (0.5, 1, 2, 4):
        h = fading_gain(200000, 'nakagami', m, rng)
        ax[1].hist(h, 100, density=True, alpha=.3)
        pdf = 2 * m ** m / math.gamma(m) * r ** (2 * m - 1) * np.exp(-m * r ** 2)
        ax[1].plot(r, pdf, label=f'm={m}')
        print(f'm={m}: mean power = {np.mean(h**2):.3f} (should be 1)')
    ax[1].set_ylim(0, 2.5); ax[1].set_title('Nakagami-m envelope (hist = generated, line = theory)'); ax[1].legend()
    for a in ax: a.set_xlabel('envelope h'); a.set_ylabel('pdf')
    plt.tight_layout(); plt.savefig('results/shammas/fading_pdfs.png', dpi=150)

    # 2) check the SNR is what we asked for (AWGN)
    x = np.sin(2 * np.pi * 440 * np.arange(32000) / FS)
    for snr in (20, 10, 0):
        n = apply_channel(x, 'awgn', snr, rng=rng) - x
        print(f'target {snr} dB -> measured {10*np.log10(np.mean(x**2)/np.mean(n**2)):.2f} dB')
    print('saved results/shammas/fading_pdfs.png')