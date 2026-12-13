# SNS Lab Project: Audio Classification (Speech / Music / Noise)

NUST CEME, Signals and Systems Lab, 46-CE, Fall 2026. Group: **Rehan, Baig, Shammas**.
**Deadline: Tue 15 Dec 2026** (no late submissions): printed report, soft copy and zipped source on LMS.
Marks: Task 50, Report 20, **Individual viva 30**.

## 1. What we are building
A system that says whether an audio clip is speech, music or noise. Audio is resampled and filtered, described with signal features (ZCR, RMS, energy, MFCCs, log-mel spectrogram, pitch), classified with a small neural network (MLP) on log-mel band statistics, and tested under AWGN, Rayleigh and Nakagami-m channels. Pitch detection and pitch shifting methods are compared.

## 2. Language
Everything is **Python** (NumPy, SciPy, PyTorch, scikit-learn, Matplotlib). The brief lists Python as a tool.

## 3. Who does what
| | Rehan | Baig | Shammas |
|---|---|---|---|
| Theme | Classifier | Data, preprocessing, features | Pitch, noise testing, demo |
| Code | `rehan/` | `baig/py/` | `shammas/` |
| Report | Classifier, training, results | Literature review, dataset, filtering, features | Pitch, noise models, conclusion; **compiles the report** |

## 4. Shared conventions
| Parameter | Value |
|---|---|
| Sample rate | 16 000 Hz, mono, float in [-1, 1] |
| Clip length | 2.0 s = 32 000 samples |
| Frame / hop | 25 ms Hamming (400) / 10 ms (160) |
| FFT length | 512 |
| Mel bands | 64, `log(S + 1e-6)`, size 64 x 198 |
| MFCCs | 13 per frame |
| Labels in files | 1 = speech, 2 = music, 3 = noise |

The constants and the feature code are in `baig/py/sns_baig.py`. It is the only place spectrograms are computed, so training and testing see the same input.

### Feature files (`data/features/<split>.mat`, written with `scipy.io.savemat`)
| Variable | Shape / type | Meaning |
|---|---|---|
| `X` | 64 x 198 x 1 x N float32 | log-mel spectrograms |
| `y` | N x 1 uint8 | labels |
| `F` | N x 45 float64 | handcrafted summary features |
| `featNames`, `files` | string arrays | column names, source clips |

### Interfaces
```text
sns_baig.preprocess(x, fs_in)        -> 32000 samples at 16 kHz     [Baig]
sns_baig.extract_logmel(x)           -> 64 x 198                    [Baig]
apply_channel(x, model, snr_db, p)   -> noisy/faded signal          [Shammas]
detect_pitch(x, fs, method)          -> f0, t                       [Shammas]
shift_pitch(x, fs, semitones, method)-> shifted signal              [Shammas]
classify.predict(X, model_path)      -> N x 3 probabilities, X is (N,1,64,198)   [Rehan]
```

## 5. Data
Noise: UrbanSound8K (without `street_music` and `children_playing`). Music: GTZAN. Speech: LibriSpeech.
2,989 clips from 837 recordings, split 70/15/15 by recording. Data is on OneDrive (link in the group WhatsApp chat), not in git.

## 6. Git rules
1. Work on your own branch and touch only your own folders.
2. Pull before you start working.
3. Never add an AI tool or agent as a co-author or contributor.
4. Datasets and `.mat` files never go into git.

## 7. Viva: everyone must know the whole pipeline
1. Sampling and resampling: why 16 kHz, anti-alias filtering.
2. Filters: LPF/HPF/BPF, FIR vs IIR, Butterworth response.
3. Features: ZCR, RMS, energy, framing and windowing, the MFCC chain.
4. Pitch: autocorrelation, cepstrum, NCF; resampling vs phase vocoder.
5. MLP: band statistics, ReLU, softmax, cross-entropy, overfitting, confusion matrix.
6. Noise models: AWGN and SNR in dB, Rayleigh, Nakagami-m.
7. Results: accuracy, common confusions, why noise breaks the clean-trained model.

Mon 14 Dec: cross-teach session (20 minutes each), code freeze 6 PM.
