# Baig's part: data, preprocessing, features

MATLAB is the primary language (TASKS_Baig.md); the `py/` folder is a
**faithful Python mirror** of the same math, used because this machine has no
MATLAB installed. Both produce the identical `.mat` feature files (README §4.2).

## MATLAB (on a machine with MATLAB + Audio Toolbox)

```matlab
addpath(genpath(root)); rmpath(genpath(fullfile(root,'data')));
cfg = sns_config();
preprocess_audio(xRaw, fsRaw, cfg)      % -> 1x32000 double, 16 kHz
S = extract_logmel(x, cfg)              % 64x198 single
f = extract_features(x, cfg)            % struct, f.vec = 1x45
xa = augment_audio(x, cfg, 'noise')     % 'gain','timeshift','noise','pitch','stretch'
build_features                          % -> data/features/{train,val,test}.mat
filter_plots                            % -> results/baig/filters_*.png etc.
```

## Python mirror (any machine with numpy/scipy/torch)

```bash
# 1. real source recordings from the internet (US8K noise + GTZAN music + LibriSpeech)
#    downloads go to tmp/dl/ (~2.1 GB, slow on a 1 MB/s line)
python baig/py/extract_real.py

# 2. cut 2 s clips + recording-level 70/15/15 split  -> data/clips/
python baig/py/make_dataset.py

# 3. feature .mat files  -> data/features/{train,val,test}.mat
python baig/py/build_features.py

# 4. figures + demo samples
python baig/py/filter_plots.py
python baig/py/feature_plots.py
python baig/py/make_demo_samples.py

# 5. prove the .mat loads through Rehan's classifier pipeline (hand-off check)
python baig/py/test_format.py
```

`make_dataset.py` falls back to procedural stand-in clips when `data/raw`
is empty (same spirit as `rehan/make_synthetic.py`).

## What ships to the group
- `data/clips/`, `data/features/*.mat` -> shared OneDrive (NOT git; .gitignore)
- `demo/samples/*.wav` (2 per class) -> Shammas's demo
- `report/baig_section.md` / `baig.docx` -> Shammas's report compile
- `results/baig/*.png` -> report figures

The `.mat` files are `-v7`-equivalent, no categorical/string/tables, so
`scipy.io.loadmat` reads them back exactly as `rehan/sns_cnn/data.py`
expects: `X` (64,198,1,N) float32, `y` uint8 1/2/3, `F` (N,45) double.
