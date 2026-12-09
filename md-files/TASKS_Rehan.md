# TASKS: Rehan (CNN classifier, Python + PyTorch)

Read `README_overview.md` first: it has the project summary, shared parameters, repo layout and timeline.

## Your part in one line
Build, train and evaluate a **PyTorch CNN that classifies a 64×198 log-mel spectrogram as speech, music or noise**, and expose it as a command-line tool `rehan/classify.py` that the MATLAB side calls. (Brief component 4.) You also set up the GitHub repo.

Key rule: **you never compute spectrograms from audio for real data.** Baig's MATLAB `extract_logmel.m` does that and hands you `.mat` files. Your code starts at the spectrogram.

## Inputs
| What | From | When | Stand-in until then |
|---|---|---|---|
| `data/features/{train,val,test}.mat` (`X` 64×198×1×N, `y` 1/2/3) | Baig | Fri 11 Dec, 11 PM | Your own synthetic spectrograms (step 3) |
| `data/features/train_channel.mat` (training set passed through random fading + noise) | Shammas | Sat 12 Dec, 11 PM | skip that step until it lands |

## Outputs (what others depend on)
| What | To | When |
|---|---|---|
| `rehan/requirements.txt` (so Shammas can install the same env) | Shammas | **Wed 9 Dec** |
| `rehan/classify.py --dummy` working (CLI contract in README §4.3) | Shammas (bridge testing) | **Thu 10 Dec** |
| `models/cnn_model.pt` + `classify.py` real mode | Shammas (robustness, demo) | **Sat 12 Dec, 8 PM** |
| `models/cnn_model_channel.pt` | Shammas | Sun 13 Dec, 2 PM |
| `results/rehan/*.png`, `cnn_metrics.csv` | Report | Sun 13 Dec |

## Steps

1. **Wed 9: create the GitHub repo** (done: public, https://github.com/HopzAlot/sns-audio-semProject-.git), add Baig and Shammas as collaborators, commit the folder layout from README §5, `.gitignore`, `common/sns_config.m` (code in README §4.1) and the README. Create the shared OneDrive `data/` folder and note in the README that the link was shared on WhatsApp. Work on a branch called `rehan`.
2. **Wed 9: Python env.** Python 3.11, `torch` (CPU build is fine), `numpy`, `scipy`, `scikit-learn`, `matplotlib`, `pandas`, plus `librosa` (only for synthetic data). Pin versions in `rehan/requirements.txt` and commit it the same day so Shammas can install it.
3. **Wed 9: synthetic stand-in data** (`rehan/make_synthetic.py`), ~300 clips per class, 16 kHz, 2 s:
   - *speech-like*: harmonic series with f0 gliding in 100-220 Hz, amplitude-modulated at ~4 Hz (syllable rate).
   - *music-like*: sums of sustained notes (chords) with stable pitch, note changes every 0.25-0.5 s.
   - *noise*: white / pink / band-limited noise with random envelopes.
   Compute log-mel with librosa using the README parameters (`sr=16000, n_fft=512, win_length=400, hop_length=160, window='hamming', n_mels=64, center=False`, then `log(S+1e-6)`), pad the time axis to 198 frames, and save with `scipy.io.savemat` in **exactly** the feature-file format (`X` as 64×198×1×N float32, `y` uint8 1/2/3). Your loader then works unchanged when Baig's real files arrive. (Synthetic spectrograms only need to be "close enough"; they get thrown away later.)
4. **Thu 10: `classify.py --dummy`** first (takes an hour, unblocks Shammas): parse `--in/--out/--model/--dummy`, load `X`, write the CSV with header `idx,label,p_speech,p_music,p_noise`. In dummy mode return e.g. `[0.6, 0.3, 0.1]` for every clip. Merge to `main` and tell Shammas.
5. **Thu 10: data loader** (`sns_cnn/data.py`): `loadmat` → `X.transpose(3,2,0,1)` → `(N,1,64,198)`, `y-1` → 0..2. Per-band mean/std normalisation computed **on the training set only**; store these stats inside the checkpoint so `classify.py` applies the same normalisation. Also check Baig's first small test file loads (README §4.2).
6. **Thu 10: network** (`sns_cnn/model.py`), suggested starting point (guess, tune as needed):
   ```
   input (1, 64, 198)
   [Conv2d 3x3, 16] → BatchNorm → ReLU → MaxPool 2x2
   [Conv2d 3x3, 32] → BatchNorm → ReLU → MaxPool 2x2
   [Conv2d 3x3, 64] → BatchNorm → ReLU → MaxPool 2x2
   AdaptiveAvgPool2d(1) → Dropout 0.3 → Linear 64→3   (softmax in loss / at inference)
   ```
   Small on purpose: ~25k parameters, trains in minutes on CPU.
7. **Thu 10 – Fri 11: `train.py`**: Adam lr 1e-3, batch 32, up to 30 epochs, `CrossEntropyLoss`, early stopping on val loss (patience 5), save the best checkpoint `{state_dict, mean, std, classes, config}` to `models/cnn_model.pt`. Fix the random seed. Save train/val loss and accuracy curves to `results/rehan/cnn_training.png`.
8. **Fri 11: `evaluate.py`** on `test.mat`: accuracy, per-class precision/recall/F1 (`sklearn.metrics.classification_report`), confusion matrix figure, `results/rehan/cnn_metrics.csv`.
9. **Fri 11: `classify.py` real mode**: load checkpoint, normalise, softmax, write CSV, batch internally (e.g. 256 at a time). Run it on `test.mat` and check the accuracy matches `evaluate.py`.
10. **Sat 12: retrain on Baig's real features.** Tune if needed (more filters, SpecAugment-style time/frequency masking, class weights if classes are unbalanced). Freeze by 8 PM, commit `models/cnn_model.pt`, merge to `main`, tell the group.
11. **Sun 13 morning: robustness experiment**: retrain on `train_channel.mat` (Shammas's fading + noise version of the training set) → `models/cnn_model_channel.pt`. Shammas's harness runs both models across SNRs; you write up "clean-trained vs channel-trained" in your report section.
12. **Sun 13: optional baseline** (1 h, good for the report): `sklearn` SVM or MLP on Baig's 45-dim handcrafted vector `F`, so the report can compare "CNN on log-mel vs classifier on handcrafted features".
13. **Sun 13: write your report sections** (~4-6 pages): CNN theory (convolution as learned 2-D filtering, pooling, softmax, cross-entropy), why log-mel input, architecture table, training setup, learning curves, test confusion matrix, per-class metrics, discussion of confusions, channel-training result, and a short "system design" paragraph on the MATLAB↔Python split.
14. **Tue 15: zip the repo and upload to LMS**, with a short "how to run" section in the README (MATLAB path setup + `pip install -r rehan/requirements.txt`).

## Deliverables checklist
- [ ] GitHub repo + layout + `common/sns_config.m`, shared OneDrive `data/` folder
- [ ] `rehan/requirements.txt`, `make_synthetic.py`, `sns_cnn/{config,data,model}.py`, `train.py`, `evaluate.py`, `classify.py`
- [ ] `models/cnn_model.pt`, `models/cnn_model_channel.pt`
- [ ] `results/rehan/cnn_training.png`, `cnn_confusion.png`, `cnn_metrics.csv`
- [ ] Report sections handed to Shammas by Sun 13 Dec night

## Viva questions you will likely get on your part
- Why a CNN on a spectrogram instead of on the raw waveform?
- How is a 2-D convolution layer related to the convolution sum we did in class?
- What does max pooling do, and why does it help with small time shifts?
- What is softmax / cross-entropy? What is overfitting and how did you detect and reduce it?
- Read your confusion matrix: which class gets confused most and why (e.g. singing vs speech, music with drums vs noise)?
- Why must clips from the same recording stay in the same split? Why normalise with training-set statistics only?
- Why Python for this part, and how does MATLAB get predictions out of it?

Also be ready for questions on the other two parts (README §8).
