# SNS Lab Project: Audio Classification (Speech / Music / Noise)

NUST CEME, Signals and Systems Lab, 46-CE, Fall 2026
Group: **Rehan, Baig, Shammas**
**Hard deadline: Tuesday 15 Dec 2026** (no late submissions). Submit hard-copy report + soft copy + zipped source on LMS.
Marks: Task 50 · Report 20 · **Individual viva 30**

> Items marked **(guess)** are my assumptions, not from the brief. Change them as a group on day 1 if you disagree, but change them for everyone at once.

---

## 1. What we are building (one paragraph)

A system that takes an audio clip and says whether it is **speech, music or noise**. Audio is cleaned (resampled, filtered, trimmed), described with signal features (ZCR, RMS, energy, MFCCs, log-mel spectrogram, pitch), classified with a **CNN** on log-mel spectrograms, and then stress-tested under **AWGN, Rayleigh and Nakagami-m** channel conditions. We also implement and compare **pitch detection** and **pitch shifting** methods, as the brief asks.

## 2. Language decision

| Part | Language | Why |
|---|---|---|
| Preprocessing, features, pitch, noise models, robustness tests, demo (Baig, Shammas) | **MATLAB** (Signal Processing, Audio, Statistics toolboxes) | The brief says MATLAB is preferable |
| CNN training and inference (Rehan) | **Python 3.11 + PyTorch** | Rehan's MATLAB setup is unreliable; the brief allows Python |

How the two sides fit together (one rule to remember):
**All signal processing happens in MATLAB. Python only ever sees log-mel spectrograms in `.mat` files.**
So Baig's `extract_logmel.m` is the only place spectrograms are computed, the CNN is always fed exactly what it was trained on, and Rehan never has to reimplement MATLAB maths in Python.

## 3. The split

Each part can be built from day 1 without waiting on anyone, using the stand-ins listed.

| | **Rehan** | **Baig** | **Shammas** |
|---|---|---|---|
| Theme | Classification (CNN) | Data + preprocessing + features | Pitch + noise testing + demo |
| Language | Python (PyTorch) | MATLAB | MATLAB |
| Brief components covered | 4 (Audio Classification) | 1 (Lit review), 2 (Data collection & preprocessing) | 3 (Pitch detection), 5 (Testing & evaluation), 6 (Demo + report compile) |
| Main code | `rehan/` CNN design, training, evaluation, `classify.py` CLI | `baig/` dataset build, filters, augmentation, ZCR/RMS/energy/MFCC/log-mel | `shammas/` pitch detection (3 methods), pitch shifting (2 methods), channel models, MATLAB→Python bridge, robustness tests, demo |
| Delivers to others | `models/mlp_model.pt`, `rehan/classify.py`, `rehan/requirements.txt` | `data/clips/`, `data/features/*.mat`, `extract_logmel.m`, `preprocess_audio.m`, demo sample wavs | `apply_channel.m`, `shift_pitch.m`, `classify_audio.m` (bridge), `train_channel.mat`, robustness results, demo |
| Stand-in until real input arrives | Synthetic speech/music/noise spectrograms made in Python | none needed (first in chain) | `classify.py --dummy` (Rehan ships it Thu) or `classify_audio_stub.m` |
| Report sections | CNN theory, architecture, training, results, confusion matrix | Literature review, dataset, filtering, features | Pitch methods + comparison, noise models + robustness results, conclusion; **compiles final report** |

Workload check: each person has one "heavy" build (CNN / dataset+features / pitch+noise), one report chunk of ~4-6 pages, and one or two hand-offs.

## 4. Shared interfaces (everyone must follow these)

### 4.1 Signal conventions
| Parameter | Value |
|---|---|
| Sample rate `fs` | **16 000 Hz**, mono, `double` in [-1, 1] |
| Clip length | **2.0 s = 32 000 samples** (zero-pad or trim) |
| Frame / hop | 25 ms Hamming (400 samples) / 10 ms (160 samples) |
| FFT length | 512 |
| Mel bands | 64 (log-mel, `log(S + 1e-6)`) → spectrogram size **64 × 198** |
| MFCCs | 13 coefficients per frame (from the same mel filterbank) |
| Class labels | integers **1 = speech, 2 = music, 3 = noise** in files (MATLAB code may convert to `categorical` internally) |

All MATLAB numbers live in one file, so nobody hard-codes them:

```matlab
% common/sns_config.m
function cfg = sns_config()
cfg.fs        = 16000;
cfg.clipSec   = 2.0;
cfg.clipLen   = 32000;
cfg.winLen    = 400;          % 25 ms
cfg.hopLen    = 160;          % 10 ms
cfg.nfft      = 512;
cfg.nMels     = 64;
cfg.nMfcc     = 13;
cfg.nFrames   = 198;
cfg.classes   = {'speech','music','noise'};   % index = label number
cfg.root      = fileparts(fileparts(mfilename('fullpath')));
cfg.python    = getenv('SNS_PYTHON');          % path to python with torch installed
if isempty(cfg.python), cfg.python = 'python'; end
end
```

Python mirrors it in `rehan/sns_cnn/config.py` (`CLASSES = ['speech','music','noise']`, `N_MELS = 64`, `N_FRAMES = 198`).

### 4.2 Feature file format (`data/features/<split>.mat`, saved with `save(..., '-v7')`)

Must load in both MATLAB and Python `scipy.io.loadmat`. That means **no `categorical`, no `string`, no tables** in these files (scipy cannot read MATLAB objects).

| Variable | Size / type | Meaning |
|---|---|---|
| `X` | 64 × 198 × 1 × N `single` | log-mel spectrograms (CNN input) |
| `y` | N × 1 `uint8` | labels 1/2/3 (speech/music/noise) |
| `F` | N × 45 `double` | handcrafted summary vector: mean+std of ZCR, RMS, energy (6) + mean+std of 13 MFCCs (26) + 13 delta-MFCC means (13) |
| `featNames` | 1 × 45 `cell` of char | column names for `F` |
| `files` | N × 1 `cell` of char | relative path of the source clip |

In Python: `d = scipy.io.loadmat(p); X = d['X'].transpose(3, 2, 0, 1)  # (N,1,64,198)`, `y = d['y'].ravel() - 1  # 0..2`.

### 4.3 Function signatures (owner in brackets)

```matlab
% ---- MATLAB ----
y          = preprocess_audio(x, fsIn, cfg)        % [Baig] mono, resample to 16k, band-pass, normalise, pad/trim to 2 s
S          = extract_logmel(x, cfg)                % [Baig] 64x198 single
f          = extract_features(x, cfg)              % [Baig] struct: zcr, rms, energy, mfcc (13xT), vec (1x45)
xa         = augment_audio(x, cfg, type)           % [Baig] type: 'gain','timeshift','noise','pitch','stretch'
[f0, t]    = detect_pitch(x, fs, method)           % [Shammas] method: 'autocorr','cepstrum','ncf'
y          = shift_pitch(x, fs, semitones, method) % [Shammas] method: 'resample','phasevocoder'
y          = apply_channel(x, model, snrdB, p)     % [Shammas] model: 'awgn','rayleigh','nakagami'; p.m for Nakagami
[lab, sc]  = classify_audio(x, fs)                 % [Shammas, bridge] one clip -> label (char) + 1x3 scores
[labs, SC] = classify_batch(X, modelPath)          % [Shammas, bridge] 64x198x1xN -> Nx1 labels + Nx3 scores
```

```text
# ---- Python CLI ---- [Rehan]
python rehan/classify.py --in <specs.mat> --out <preds.csv> [--model models/mlp_model.pt] [--dummy]
  <specs.mat> : variable X, 64x198x1xN single (same layout as feature files; y optional)
  <preds.csv> : header  idx,label,p_speech,p_music,p_noise   (idx 1-based, label = speech|music|noise)
  --dummy     : ignores the model, returns fixed fake scores (lets the bridge be tested before the model exists)
  exit code 0 on success, non-zero + message on stderr on failure
```

The MATLAB bridge (`classify_batch.m`) just does: save `X` to a temp `.mat` → `system([cfg.python ' rehan/classify.py --in ... --out ...'])` → `readtable` the CSV. Batching matters: starting Python + loading torch takes ~2-3 s, so robustness tests must classify hundreds of clips per call, not one.

Rule: a function's owner may change its insides any time, but **not its signature or file format** without telling the group chat.

## 5. GitHub repo layout (one public repo, created by Rehan on Wed 9: https://github.com/HopzAlot/sns-audio-semProject-.git)

A folder per person, so two people never edit the same file and merges never conflict.

```
sns-audio/
  README.md              this overview (edit only by group agreement)
  .gitignore             data/, tmp/, *.asv, __pycache__/, .venv/, *.pyc
  common/                sns_config.m          (change only by group agreement, via PR)
  baig/                  MATLAB: preprocess_audio, extract_logmel, extract_features, augment_audio, build_features, filter plots
  shammas/               MATLAB: detect_pitch, shift_pitch, apply_channel, classify_audio, classify_batch,
                         classify_audio_stub, run_robustness, make_channel_trainset
  rehan/                 Python: requirements.txt, classify.py, train.py, evaluate.py, make_synthetic.py,
                         sns_cnn/ (config.py, model.py, data.py)
  models/                mlp_model.pt (+ mlp_model_channel.pt)   only Rehan writes here (small, ~100 KB, committed)
  demo/                  run_demo.m (Shammas), samples/*.wav (Baig, 2 per class)
  results/baig/  results/rehan/  results/shammas/       figures (.png) and tables (.csv), each writes only their own
  report/                baig.docx, rehan.docx, shammas.docx (own sections), final/ (Shammas only)
  data/                  NOT in git (too big) -> shared OneDrive folder, same structure:
    raw/   clips/{train,val,test}/{speech,music,noise}/*.wav   features/{train,val,test,train_channel}.mat
  tmp/                   NOT in git, temp files from the bridge
```

Git workflow (keep it simple):
- Each person works on their own branch (`rehan`, `baig`, `shammas`) and only touches their own folders.
- Merge into `main` at each hand-off (pull request, any one other person glances at it). Pull `main` before you start each day.
- Large files (datasets, feature `.mat` files) go in the shared OneDrive `data/` folder; post in the group chat when a new version lands.
- MATLAB users add the repo root plus `common/`, `baig/`, `shammas/` to the path (`addpath(genpath(...))`, excluding `data/`).

## 5b. Team rules (everyone, no exceptions)
1. **Always work on your own branch** (`baig`, `shammas`, `rehan`). Never commit straight to `main`; merge via pull request at each hand-off.
2. **Always pull before you start working**: `git checkout main && git pull`, then update your branch (`git checkout <yourbranch> && git merge main`). Do this every day, before touching any file.
3. **Never add an AI tool or agent as a co-author or contributor.** No `Co-Authored-By: <AI>` lines in commits, no "generated with ..." lines in commits, PRs or files. Commits carry only the three group members.
4. Touch only your own folders (section 5). Datasets and `.mat` files go on OneDrive, never into git.

## 5c. Setup notes (current status)
- Repo (public): https://github.com/HopzAlot/sns-audio-semProject-.git . Send Rehan your GitHub username to be added as a collaborator. Run steps are in the root `README.md`.
- Data lives on a shared **OneDrive** folder; the link was shared in the group WhatsApp chat.
- `rehan/classify.py --dummy` is **already working** (no need to wait for Thu 10). Example: `python rehan/classify.py --in specs.mat --out preds.csv --dummy`.
- Set the env var `SNS_PYTHON` to the Python that has torch (the venv from `rehan/requirements.txt`), e.g. `rehan/.venv/bin/python` (Windows: `rehan\.venv\Scripts\python.exe`). `sns_config.m` reads it as `cfg.python`.
- In `preds.csv` the `label` column is **text** (`speech`, `music` or `noise`), not a number. `classify_batch.m` must read it as a string and map it with `cfg.classes`.
- Features must be saved with `-v7` and contain no `categorical`, `string` or table values, or Python cannot read them. Baig: send Rehan a tiny test `.mat` early so the loader can be checked.

## 5d. Change on 13 Dec: classifier model
The main classifier is now a **small neural network (MLP) on log-mel band statistics** (mean and std of each of the 64 bands, 128 inputs, 32 hidden units, about 4,200 parameters), not the CNN. It scores 98.5% on the clean test set, the same as the CNN.
- **Interface unchanged:** `classify.py` still takes `X` (64x198x1xN) and writes the same CSV.
- **File names changed:** `models/mlp_model.pt` (default) and `models/mlp_model_channel.pt`.
- Where the older text says "CNN" for the deployed model, read "MLP". The CNN stays as a comparison (`train.py --arch cnn`).

## 6. Timeline (today is Wed 9 Dec)

| Date | Rehan | Baig | Shammas | Group checkpoint |
|---|---|---|---|---|
| **Wed 9 Dec** | Create repo + layout + `sns_config.m`; Python env; synthetic data generator | Download datasets; write `preprocess_audio` | Write `apply_channel`, `classify_audio_stub`; install Python + torch from `rehan/requirements.txt` | Agree on this README tonight |
| **Thu 10 Dec** | CNN training on synthetic data; **ship `classify.py --dummy`** | Clips cut + split; filters done | Pitch detection, 3 methods; bridge `classify_batch.m` tested against `--dummy` | **Bridge works end to end** |
| **Fri 11 Dec** | Eval script (confusion matrix); `classify.py` real mode | `extract_logmel`, `extract_features`, augmentation; **deliver `features/*.mat` by 11 PM** | Pitch shifting, 2 methods; pitch-method comparison figure | **Hand-off 1: features** |
| **Sat 12 Dec** | Train on real data; tune; **deliver `mlp_model.pt` by 8 PM** | Lit review + dataset/features report sections | Robustness harness on dummy; demo script; **`train_channel.mat` by 11 PM** | **Hand-off 2: model** |
| **Sun 13 Dec** | Retrain on `train_channel.mat` → `mlp_model_channel.pt` by 2 PM; CNN report section | Feature distribution figures | Robustness runs for both models (AWGN/Rayleigh/Nakagami × SNR); results section | |
| **Mon 14 Dec** | Review report; **viva cross-teach session (2 h, all three)** | same | Compile final report; print | **Freeze code 6 PM** |
| **Tue 15 Dec** | Zip repo (+ README on how to run), upload LMS, submit hard copy | | | **Submit** |

If a hand-off slips, the downstream person keeps using the stand-in and swaps in the real thing the moment it lands. Nobody waits.

## 7. Datasets (guess, confirm on day 1)
- **Noise:** UrbanSound8K (named in the brief). Use classes air_conditioner, car_horn, drilling, engine_idling, jackhammer, siren, gun_shot, dog_bark. **Exclude** `street_music` and `children_playing` (they are music/speech-like and would poison the noise class).
- **Speech and music:** UrbanSound8K has no clean speech/music classes, so we need a second source. Suggested: **GTZAN Music/Speech collection** (64 speech + 64 music files, 30 s each, small download). Add LibriSpeech `dev-clean` if more speech is needed.
- Target roughly **800-1000 clips per class**, split 70/15/15 **by source recording** (all clips from one recording go to the same split, otherwise test accuracy is fake-high).

## 8. Viva: understand the whole pipeline (30 marks are individual)

The examiner can ask anyone about any part. Each person must be able to explain, without notes:

1. **Sampling & resampling**: why 16 kHz is enough (Nyquist, speech < 8 kHz), anti-alias filtering before downsampling.
2. **Filters**: LPF/HPF/BPF, FIR vs IIR, cutoff choice, what a Butterworth magnitude response looks like.
3. **Features**: ZCR (high for noise/fricatives, low for voiced speech), RMS and energy, framing + windowing, the MFCC chain (pre-emphasis → frame → window → FFT → mel filterbank → log → DCT), why log-mel suits a CNN.
4. **Pitch**: autocorrelation peak picking, cepstrum (pitch as a quefrency peak), NCF; why noise has no stable pitch, speech has a 85-255 Hz f0 contour, music has steady notes. Pitch shift by resampling (changes duration) vs phase vocoder (keeps duration).
5. **CNN**: convolution as learned 2-D filtering (link to LTI convolution from class), pooling, ReLU, softmax, cross-entropy, train/val/test split, overfitting, confusion matrix, precision/recall.
6. **Noise models**: AWGN and SNR in dB; Rayleigh fading (envelope of complex Gaussian, many scatterers, no line of sight); Nakagami-m (m = 1 is Rayleigh, m > 1 milder fading, m = 0.5 worst). How accuracy drops with SNR.
7. **System design**: why the project uses two languages and how they talk (MATLAB computes spectrograms, Python CNN reads them from `.mat`, results come back as CSV).
8. **Results**: our final accuracy, which class is confused with which, and why.

Mon 14 Dec cross-teach: each person presents their part for 20 minutes, the other two ask viva-style questions. Each TASKS file lists the questions you are most likely to get on your own part.

## 9. Files
- `TASKS_Rehan.md`: CNN classifier (Python), repo setup
- `TASKS_Baig.md`: dataset, preprocessing, features, lit review (MATLAB)
- `TASKS_Shammas.md`: pitch detection/shifting, noise models, MATLAB→Python bridge, robustness testing, demo, report compile (MATLAB)
