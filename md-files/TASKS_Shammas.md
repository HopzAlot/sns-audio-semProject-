# TASKS: Shammas (pitch, noise testing, demo, report compile)

Read `README_overview.md` first.

## Code (`shammas/`)
- `detect_pitch.py` autocorrelation, cepstrum, NCF
- `shift_pitch.py` resampling and phase vocoder
- `apply_channel.py` AWGN, Rayleigh, Nakagami-m
- `make_channel_trainset.py` channel-affected training set
- `run_robustness.py` accuracy vs SNR, clean-trained vs channel-trained model
- `run_demo.py` demo on sample clips, using `models/mlp_model_channel.pt`

Use `sns_baig.extract_logmel` for features and `classify.predict` for predictions.

## Outputs
- `results/shammas/` figures and tables
- Report sections: pitch detection and shifting, noise models, robustness, conclusion
- Final compiled report, printed by Mon 14 Dec

## Viva questions
- How does autocorrelation find pitch? Why does the cepstrum separate pitch from the envelope?
- Which pitch method was most robust to noise?
- Why does resampling change duration, and how does a phase vocoder avoid it?
- What does Rayleigh fading model? What is the Nakagami m parameter?
- What does SNR in dB mean? Which class suffered most, and did channel training help?
