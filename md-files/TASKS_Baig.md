# TASKS: Baig (dataset, preprocessing, features, literature review)

Read `README_overview.md` first: it has the project summary, shared parameters, repo layout and timeline.

## What the project is
We are building a system that classifies a 2 s audio clip as **speech, music or noise** (NUST CEME SNS Lab, due **Tue 15 Dec 2026**). Rehan builds the MLP classifier, Shammas does pitch detection/shifting, noise-model testing and the demo. **You own the data and the signal-processing front end**: everything that turns raw audio files into clean clips and features. (Brief components 1 and 2.)

**Language:** you work in **MATLAB**. Rehan's MLP classifier is in Python, but you don't need any Python: he reads your `.mat` feature files directly, so the only thing that matters is that you follow the file format in README §4.2 exactly.

## Your part in one line
Build the dataset, write the preprocessing (filters, resampling, normalisation), augmentation, and feature extraction (ZCR, RMS, energy, MFCC, log-mel), produce the feature files, and write the literature review.

## Inputs
| What | From | Stand-in |
|---|---|---|
| Public datasets | Internet (see README §7) | not needed |
| `shift_pitch.m` (for the `'pitch'` augmentation) | Shammas, Fri 11 Dec | MATLAB `shiftPitch(x, semitones)` (Audio Toolbox) |

You are first in the chain, so you never wait on anyone.

## Outputs (others depend on these)
| What | To | When |
|---|---|---|
| `baig/preprocess_audio.m`, `baig/extract_logmel.m` | Rehan, Shammas | **Fri 11 Dec** |
| `data/clips/{train,val,test}/{speech,music,noise}/*.wav` | Shammas (pitch tests, demo samples) | Thu 10 Dec |
| `data/features/{train,val,test}.mat` in the README §4.2 format (on the shared OneDrive) | Rehan | **Fri 11 Dec, 11 PM** |
| Lit review + dataset/preprocessing/features report sections | Shammas (report compile) | Sun 13 Dec night |

## Steps

1. **Wed 9: download data** (README §7) into the shared OneDrive `data/raw/`. Clone the GitHub repo Rehan creates and work on a branch called `baig`, only inside `baig/`, `results/baig/`, `report/baig.docx` and `demo/samples/`. UrbanSound8K for noise (exclude `street_music`, `children_playing`); GTZAN Music/Speech for speech and music (guess, any clean speech/music set is fine).
2. **Wed 9: `preprocess_audio(x, fsIn, cfg)`**:
   - stereo → mono (average channels)
   - resample to 16 kHz with `resample` (it applies the anti-alias low-pass for you; know this for the viva)
   - **band-pass filter 50 Hz – 7.5 kHz** (Butterworth, order 4, `filtfilt` for zero phase) to remove DC/rumble and content near Nyquist (guess on cutoffs; justify whatever you pick)
   - peak-normalise to 0.95, then pad/trim to exactly 32 000 samples
3. **Thu 10: cut clips and split.** Cut each long recording into non-overlapping 2 s clips, drop silent clips (RMS below a threshold). Split 70/15/15 **by source recording**, not by clip. Aim for ~800-1000 clips per class and roughly balanced classes. Save as wav in the folder layout. Copy 2 clips per class to `demo/samples/` (in git) for Shammas.
4. **Thu 10: filter study for the report**: plot magnitude/phase response of your LPF, HPF and BPF (`freqz`), and a before/after spectrogram of one noisy clip. This covers the "digital filters like low-pass, high-pass, band-pass" part of the brief.
5. **Fri 11: `extract_features(x, cfg)`**: frame with the README frame/hop, Hamming window, then per frame:
   - **ZCR**, **RMS**, **energy** (write these yourself, not toolbox calls; they are 1-2 lines each and examiners like it)
   - **13 MFCCs** (`mfcc` from Audio Toolbox is fine, but know every step of the chain) and delta-MFCCs
   - `f.vec` = 1×45 summary vector in the README order
6. **Fri 11: `extract_logmel(x, cfg)`**: 64×198 single, exactly as in README §4.1. This is **the only place in the whole project where spectrograms are computed**: the classifier is trained on your output and Shammas's bridge also calls your function at test time, so it must be deterministic and must not change after Fri 11 without telling the group. Suggested call:
   ```matlab
   S = melSpectrogram(x, cfg.fs, 'Window', hamming(cfg.winLen,'periodic'), ...
       'OverlapLength', cfg.winLen-cfg.hopLen, 'FFTLength', cfg.nfft, 'NumBands', cfg.nMels);
   S = single(log(S + 1e-6));   % 64 x 198
   ```
7. **Fri 11: `augment_audio(x, cfg, type)`**: `'gain'` (±6 dB), `'timeshift'` (circular shift up to 0.5 s), `'noise'` (white noise at 20-30 dB SNR), `'pitch'` (±2 semitones, speech and music only), `'stretch'` (0.9-1.1×). Apply to the **training split only**, ~1 augmented copy per clip.
8. **Fri 11: build feature files** (`baig/build_features.m`): loop over clips, fill `X`, `y`, `F`, `featNames`, `files`, save each split with `save(..., '-v7')` to the shared OneDrive `data/features/`.
   - `y` is `uint8` 1/2/3 (speech/music/noise), **not** `categorical`; `files` and `featNames` are **cell arrays of char**, not `string`. Python's `scipy.io.loadmat` cannot read MATLAB `categorical`/`string`/`table` objects.
   - Sanity check: `size(X)` is `[64 198 1 N]`, `class(X)` is `single`, class counts look balanced.
   - Best check: ask Rehan to run `python -c "import scipy.io as s; d=s.loadmat('val.mat'); print(d['X'].shape, d['y'].ravel()[:10])"` on your first small file on Thu so format problems show up a day early.
   - Post in the group chat when the final files are on OneDrive.
9. **Sat 12 – Sun 13: feature analysis figures**: per-class boxplots of ZCR, RMS, energy and first few MFCC means (shows speech/music/noise differ even before the classifier), and one example waveform + spectrogram + MFCC image per class.
10. **Sat 12 – Sun 13: write report sections** (~4-6 pages):
    - **Literature review** (brief component 1): structure of audio signals, speech production (source-filter), pitch, mel scale and MFCCs, prior work on speech/music/noise discrimination and neural networks on spectrograms. 6-10 references (textbooks + papers).
    - Dataset description, preprocessing chain, filter design, feature definitions with equations, augmentation, feature analysis figures.

## Deliverables checklist
- [ ] `baig/preprocess_audio.m`, `extract_features.m`, `extract_logmel.m`, `augment_audio.m`, `build_features.m`
- [ ] `data/clips/...` and `data/features/{train,val,test}.mat`
- [ ] `demo/samples/` wavs (2 per class)
- [ ] `results/baig/filters_*.png`, `features_boxplots.png`, `examples_per_class.png`
- [ ] Lit review + your report sections to Shammas by Sun 13 Dec night

## Viva questions you will likely get on your part
- Why 16 kHz? What happens if you downsample without an anti-alias filter?
- Draw the MFCC pipeline and explain each block (why mel? why log? why DCT?).
- Why is ZCR high for noise and low for voiced speech? What does RMS tell you that ZCR doesn't?
- Why Hamming window and overlapping frames?
- FIR vs IIR; why `filtfilt`?
- Why split by recording instead of by clip?

Also be ready for questions on the other two parts (README §8).
