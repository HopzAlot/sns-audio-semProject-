# TASKS: Shammas (pitch detection & shifting, noise-model testing, demo, report compile)

Read `README_overview.md` first: it has the project summary, shared parameters, repo layout and timeline.

## What the project is
We are building a system that classifies a 2 s audio clip as **speech, music or noise** (NUST CEME SNS Lab, due **Tue 15 Dec 2026**). Baig builds the dataset, filters and features in MATLAB; Rehan builds the MLP classifier in Python (PyTorch). **You own pitch analysis, the noise/channel models and robustness testing, the small MATLAB→Python bridge that lets MATLAB call Rehan's MLP classifier, the demo, and putting the final report together.** (Brief components 3, 5 and 6.)

**Language:** you work in **MATLAB**. You only need Python installed so MATLAB can run Rehan's `classify.py` (one `pip install -r rehan/requirements.txt`, then set the `SNS_PYTHON` environment variable to that Python's path; see README §4.1). You never edit Python code.

## Your part in one line
Implement and compare 3 pitch-detection methods and 2 pitch-shifting methods, implement AWGN / Rayleigh / Nakagami-m channel models, measure how the classifier's accuracy degrades under them, build the demo, and compile the report.

## Inputs
| What | From | When | Stand-in until then |
|---|---|---|---|
| Any speech/music/noise wavs | Baig's `data/clips/` (shared OneDrive) | Thu 10 Dec | Record your own voice + a song + a fan noise on your phone; MATLAB's example files (`audioread('Counting-16-44p1-mono-15secs.wav')`) |
| `rehan/requirements.txt` | Rehan | Wed 9 Dec | none needed |
| `rehan/classify.py --dummy` | Rehan | Thu 10 Dec | `classify_audio_stub.m` (step 1) |
| `baig/preprocess_audio.m`, `baig/extract_logmel.m` | Baig | Fri 11 Dec | `resample` + the `melSpectrogram` call shown in `TASKS_Baig.md` step 6 |
| `models/mlp_model.pt` (real model) | Rehan | **Sat 12 Dec, 8 PM** | `--dummy` mode |
| Report sections | Rehan, Baig | Sun 13 Dec night | write your own sections first |

## Outputs (others depend on these)
| What | To | When |
|---|---|---|
| `shammas/apply_channel.m` | (used by your own `make_channel_trainset`) | **Thu 10 Dec** |
| `shammas/shift_pitch.m` | Baig (augmentation) | Fri 11 Dec |
| `data/features/train_channel.mat` | Rehan (channel-robust retrain) | **Sat 12 Dec, 11 PM** |
| Robustness results (`results/shammas/robust_*.png`, `.csv`) | Report | Sun 13 Dec |
| `demo/run_demo.m` | Group, for presentation | Sun 13 Dec |
| Final compiled report (.docx + .pdf), printed | Submission | **Mon 14 Dec** |

Git: clone the repo Rehan creates, work on a branch called `shammas`, only inside `shammas/`, `results/shammas/`, `demo/run_demo.m`, `report/shammas.docx` and `report/final/`.

## Steps

1. **Wed 9: `classify_audio_stub(x, fs)`**: same signature as the real `classify_audio`. Compute mean ZCR and RMS variance; return `'noise'` if ZCR is high, `'music'` if RMS is steady, else `'speech'` (crude is fine; it only exists so your harness runs before anything else is ready). `lab` is a char label, `sc` 1×3 scores. Also install Python + `rehan/requirements.txt` today.
2. **Wed 9 – Thu 10: `apply_channel(x, model, snrdB, p)`**:
   - `'awgn'`: `y = x + n`, noise power set from signal power and `snrdB`.
   - `'rayleigh'`: multiplicative fading `y = h .* x + n`, `h = abs((randn + 1j*randn)/sqrt(2))` with **block fading** (h constant over blocks of `p.blockLen` samples, e.g. 20 ms, smoothed between blocks), then AWGN at `snrdB`.
   - `'nakagami'`: same, with `h = sqrt(gamrnd(p.m, 1/p.m))` (unit mean power). Test m = 0.5, 1 (should match Rayleigh), 2, 4.
   - Plot histograms of the generated `h` against the theoretical Rayleigh / Nakagami pdfs to prove the generator is right (good report figure).
   - (guess) The brief only says "noise models (e.g. Rayleigh, Nakagami-m)". Modelling them as **fading envelopes multiplying the signal plus AWGN** is the standard communications interpretation; state this assumption in the report.
3. **Thu 10: the MATLAB→Python bridge** (contract in README §4.3):
   - `classify_batch(X, modelPath)`: save `X` (64×198×1×N single) to `tmp/specs.mat` with `-v7`, run `system(sprintf('"%s" rehan/classify.py --in tmp/specs.mat --out tmp/preds.csv --model %s', cfg.python, modelPath))`, check the exit code, `readtable('tmp/preds.csv')`, return labels + N×3 scores.
   - `classify_audio(x, fs)`: `preprocess_audio` → `extract_logmel` → `classify_batch` with N = 1. (Slow per call, ~2-3 s for Python start-up; fine for the demo, use `classify_batch` for experiments.)
   - Test end to end on Thu against `classify.py --dummy`, so that when the real model lands nothing about plumbing can go wrong.
4. **Thu 10: `detect_pitch(x, fs, method)`**, frame-based (40 ms frames, 10 ms hop), f0 search range 50-500 Hz, return NaN for unvoiced frames (energy/clarity threshold):
   - `'autocorr'`: time-domain autocorrelation, pick the highest peak in the lag range. Write this yourself.
   - `'cepstrum'`: real cepstrum `ifft(log|fft|)`, peak in the quefrency range. Write this yourself.
   - `'ncf'`: MATLAB `pitch(x, fs, 'Method', 'NCF')` as a reference method.
5. **Fri 11: pitch-method comparison** (brief: "compare accuracy and robustness"):
   - Ground truth: synthetic tones/harmonic signals with known f0 (e.g. 110, 220, 440 Hz and a glide), plus a few speech clips where you hand-check.
   - Metric: gross pitch error (% frames off by > 20%) and mean absolute error in Hz.
   - Repeat at SNR 30, 20, 10, 5, 0 dB using your `apply_channel` → one table and one figure "pitch error vs SNR per method".
   - Also plot the f0 contour of one speech, one music and one noise clip: speech has a moving contour, music has flat steps, noise has none. This links pitch to the classification task.
6. **Fri 11: `shift_pitch(x, fs, semitones, method)`**:
   - `'resample'`: resample by factor 2^(s/12) (changes pitch **and** duration; explain why).
   - `'phasevocoder'`: time-stretch with a phase vocoder (STFT, phase advance) then resample, so duration stays the same. You may compare against MATLAB `shiftPitch`.
   - Verify with your own `detect_pitch`: shift a 220 Hz tone by +12 → expect 440 Hz. Spectrogram before/after. Merge `shift_pitch.m` to `main` and tell Baig.
7. **Sat 12: `make_channel_trainset.m`**: for every **training** clip, apply a random channel (AWGN / Rayleigh / Nakagami with random m in [0.5, 4]) at random SNR 0-20 dB, then `extract_logmel`, and save `data/features/train_channel.mat` in the same format as Baig's `train.mat` (`X`, `y` uint8, `files` cell; `F` and `featNames` can be omitted). Put it on OneDrive by 11 PM and tell Rehan.
8. **Sat 12: robustness harness** (`shammas/run_robustness.m`): for each model (AWGN, Rayleigh, Nakagami m = 0.5/1/2/4) and SNR in {∞, 20, 10, 5, 0, -5} dB: pass every test clip through `apply_channel` → `extract_logmel`, stack all spectrograms, call `classify_batch` **once** per condition, record accuracy and per-class accuracy. Build and debug it with `--dummy`.
9. **Sun 13: final robustness runs** with `models/mlp_model.pt` and (from 2 PM) `models/mlp_model_channel.pt` → `results/shammas/robust_accuracy_vs_snr.png` (one line per channel model, clean-trained vs channel-trained), `robust_results.csv`, confusion matrix at 5 dB. Write the noise-models + robustness results section.
10. **Sun 13: `demo/run_demo.m`**: for each of the 6 wavs in `demo/samples/`: play it, show waveform + spectrogram + pitch contour, print predicted label and scores via `classify_audio`; then the same clip through Rayleigh at 5 dB and show the prediction again. This is the "demonstrate performance with sample sound signals" part. Run it once on Rehan's laptop too, so the demo works on whichever machine you present from.
11. **Sun 13 – Mon 14: compile the report** (20 marks). Suggested order: Abstract · Introduction · Literature review (Baig) · Dataset & preprocessing (Baig) · Features (Baig) · Pitch detection & shifting (you) · MLP classifier + system design (Rehan) · Testing under noise models (you + Rehan's channel-training result) · Demo · Conclusion & future work (you) · References · Appendix: code listing. Consistent figure numbering and captions, one reference style. Print the hard copy Mon evening.

## Deliverables checklist
- [ ] `shammas/classify_audio_stub.m`, `apply_channel.m`, `classify_batch.m`, `classify_audio.m`, `detect_pitch.m`, `shift_pitch.m`, `make_channel_trainset.m`, `run_robustness.m`
- [ ] `data/features/train_channel.mat` (OneDrive)
- [ ] `results/shammas/fading_pdfs.png`, `pitch_error_vs_snr.png`, `pitch_contours.png`, `pitch_shift_demo.png`, `robust_accuracy_vs_snr.png`, `robust_results.csv`
- [ ] `demo/run_demo.m`
- [ ] Final report (.docx + .pdf) compiled and printed by Mon 14 Dec

## Viva questions you will likely get on your part
- How does autocorrelation find pitch? Why does the cepstrum separate pitch from the vocal-tract envelope?
- Which pitch method was most robust to noise in your tests, and why?
- Why does resampling-based pitch shifting change duration? How does a phase vocoder avoid that?
- What physical situation does Rayleigh fading model? What does the Nakagami m parameter control, and what is m = 1?
- What does SNR in dB mean? How did accuracy change from 20 dB to 0 dB, and which class suffered most? Did channel-training help?
- How does MATLAB get predictions from the Python MLP?

Also be ready for questions on the other two parts (README §8).
