# SNS Audio Classification: Speech / Music / Noise

NUST CEME, Signals and Systems Lab (46-CE), Fall 2026. Group: Rehan, Baig, Shammas.
Full spec, shared interfaces and timeline: [`md-files/README_overview.md`](md-files/README_overview.md). Per-person briefs are in `md-files/TASKS_*.md`.

**Rule:** all signal processing runs in MATLAB. Python only sees 64x198 log-mel spectrograms in `.mat` files and returns predictions as CSV.

## Repo layout
```
common/    sns_config.m (shared parameters)
baig/      MATLAB: preprocessing, features, augmentation
shammas/   MATLAB: pitch, channel models, bridge, robustness, demo
rehan/     Python: band-statistics MLP, CNN for comparison (sns_cnn/, train.py, evaluate.py, classify.py, make_synthetic.py)
models/    trained checkpoints (mlp_model.pt, mlp_model_channel.pt)
results/   figures and tables, one subfolder per person
demo/ report/ md-files/
data/      NOT in git: shared OneDrive folder, link in the group WhatsApp chat (clips + features/*.mat)
```

## How to run

### 1. MATLAB setup
```matlab
root = '/path/to/sns-audio';
addpath(genpath(root)); rmpath(genpath(fullfile(root,'data')));   % keep data/ off the path
cfg = sns_config();
% tell MATLAB which Python has torch (set once, before starting MATLAB, or use setenv):
setenv('SNS_PYTHON', fullfile(root,'rehan','.venv','bin','python'));   % Windows: rehan\.venv\Scripts\python.exe
```

### 2. Python setup (classifier)
```bash
cd sns-audio
python3 -m venv rehan/.venv
source rehan/.venv/bin/activate          # Windows: rehan\.venv\Scripts\activate
pip install -r rehan/requirements.txt    # CPU torch is enough
```
(If the pinned `torch` fails to install, use `pip install torch --index-url https://download.pytorch.org/whl/cpu` first.)

### 3. Data
Download `data/` from the shared OneDrive folder (the link was shared in the group's WhatsApp chat) into the repo root so that `data/features/{train,val,test}.mat` exist. Feature file format: see overview section 4.2.
No real data yet? Make throwaway synthetic features:
```bash
python rehan/make_synthetic.py            # writes data/features/{train,val,test}.mat
```

### 4. Train, evaluate, classify
```bash
python rehan/train.py                     # -> models/mlp_model.pt, results/rehan/mlp_training.png
python rehan/evaluate.py                  # -> results/rehan/mlp_metrics.csv, mlp_confusion.png
python rehan/train.py --train data/features/train.mat data/features/train_channel.mat --out models/mlp_model_channel.pt \
       --plot results/rehan/mlp_channel_training.png        # channel-trained model
python rehan/evaluate.py --model models/mlp_model_channel.pt --tag mlp_channel

# command-line tool used by MATLAB (classify_batch.m)
python rehan/classify.py --in specs.mat --out preds.csv [--model models/mlp_model_channel.pt] [--dummy]
```
`specs.mat` needs a variable `X` (64x198x1xN single). `preds.csv` has header `idx,label,p_speech,p_music,p_noise` with label = `speech|music|noise`. `--dummy` returns fixed fake scores without needing a model.

### 5. Git workflow and team rules
- Always work on your own branch (`rehan`, `baig`, `shammas`); never commit straight to `main`.
- Always pull before you start working (`git checkout main && git pull`, then merge `main` into your branch).
- Never add an AI tool or agent as a co-author or contributor (no `Co-Authored-By` lines, no "generated with" lines).
Work on your own branch (`rehan`, `baig`, `shammas`), touch only your own folders, open a pull request into `main` at each hand-off, and pull `main` before starting each day. Datasets and feature files stay on OneDrive, not in git.
