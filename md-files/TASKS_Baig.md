# TASKS: Baig (dataset, preprocessing, features, literature review)

Read `README_overview.md` first.

## Code (`baig/py/`)
- `sns_baig.py` preprocessing, log-mel, MFCC, features, augmentation
- `extract_real.py`, `make_dataset.py` download, cut and split clips
- `build_features.py` feature files
- `filter_plots.py`, `feature_plots.py` report figures

## Preprocessing
Mono -> 16 kHz -> 50 Hz to 7.5 kHz Butterworth band-pass (order 4, zero phase) -> peak 0.95 -> pad/trim to 2 s.

## Outputs
- `data/clips/`, `data/features/*.mat` on OneDrive, `demo/samples/`
- `results/baig/`, `report/baig.docx` (literature review, dataset, filtering, features)

## Viva questions
- Why 16 kHz? What happens if you downsample without an anti-alias filter?
- Draw the MFCC pipeline: why mel, log and DCT?
- Why is ZCR high for noise and low for voiced speech?
- Why a Hamming window and overlapping frames?
- FIR vs IIR; why zero-phase filtering?
- Why split by recording instead of by clip?
