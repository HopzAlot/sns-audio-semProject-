# SNS Audio Classification: Speech / Music / Noise

NUST CEME, Signals and Systems Lab (46-CE), Fall 2026. Group: Rehan, Baig, Shammas.
Everything is in Python. Shared spec: [`md-files/README_overview.md`](md-files/README_overview.md). Per-person briefs: `md-files/TASKS_*.md`.

## Repo layout
```
baig/      data, preprocessing, features, augmentation (code in baig/py/)
shammas/   pitch detection and shifting, channel models, robustness tests, demo
rehan/     classifier: sns_cnn/, train.py, evaluate.py, classify.py, noise_test.py
models/    mlp_model.pt (clean-trained), mlp_model_channel.pt (default)
results/   figures and tables, one folder per person
demo/ report/ md-files/
data/      NOT in git: OneDrive folder, link in the group WhatsApp chat
```

## How to run (from the repo root)

### 1. Setup
```bash
python3 -m venv rehan/.venv
source rehan/.venv/bin/activate          # Windows: rehan\.venv\Scripts\activate
pip install -r rehan/requirements.txt    # CPU torch is enough
```

### 2. Data
Download `data/` from OneDrive into the repo root. To rebuild features from `data/clips/`:
```bash
python baig/py/build_features.py         # data/features/{train,val,test}.mat
python shammas/make_channel_trainset.py  # data/features/train_channel.mat
```

### 3. Train and evaluate
```bash
python rehan/train.py                                  # models/mlp_model.pt
python rehan/train.py --train data/features/train.mat data/features/train_channel.mat \
       --out models/mlp_model_channel.pt --plot results/rehan/mlp_channel_training.png
python rehan/evaluate.py --model models/mlp_model_channel.pt --tag mlp_channel
python rehan/noise_test.py                             # accuracy under white noise
```

### 4. Classify
```bash
python rehan/classify.py --in specs.mat --out preds.csv [--model models/mlp_model_channel.pt] [--dummy]
```
`specs.mat` needs `X` (64x198x1xN float32). `preds.csv` header: `idx,label,p_speech,p_music,p_noise`.
From Python: `from classify import predict` returns the three probabilities per clip.

### 5. Demo and report
```bash
python demo/classify_wav.py my_recording.wav ...      # any .wav file
python shammas/run_demo.py --model models/mlp_model_channel.pt
python report/make_final.py                           # report/final/SNS_report.docx
```

## Team rules
- Work on your own branch (`rehan`, `baig`, `shammas`); never commit straight to `main`.
- Pull before you start working.
- Never add an AI tool or agent as a co-author or contributor.
- Datasets and feature files stay on OneDrive, not in git.

## Own microphone

Put recordings in `data/own/` as `{speech,music,noise}_train*.wav` and `{class}_test.wav`, then:

```bash
python rehan/add_mic_data.py
python rehan/train.py --train data/features/train.mat data/features/train_channel.mat data/features/train_mic.mat --val data/features/val_mic.mat --seed 1 --out models/mlp_model_mic.pt --plot results/rehan/mlp_mic_training.png
python rehan/test_mic.py
python demo/classify_wav.py --mic my_file.wav
```
