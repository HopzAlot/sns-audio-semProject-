# TASKS: Rehan (classifier)

Read `README_overview.md` first.

## Code
- `rehan/sns_cnn/` config, data loader, models (MLP, and a CNN for comparison)
- `rehan/train.py`, `evaluate.py`, `classify.py`, `noise_test.py`, `baseline.py`

## Model
log-mel (64 x 198) -> mean and std of each band (128 values) -> Linear 32, ReLU, Dropout 0.3 -> Linear 3 -> softmax.
Weighted cross-entropy, Adam 0.001, batch 32, early stopping. Normalisation uses training-set statistics only.

## Outputs
- `models/mlp_model.pt`, `models/mlp_model_channel.pt` (default)
- `results/rehan/`, `report/rehan.docx`

## Viva questions
- Why an MLP on band statistics instead of a CNN or the raw waveform?
- What do the mean and standard deviation of each mel band tell you?
- What information do band statistics lose?
- What are softmax and cross-entropy? How did you detect and limit overfitting?
- Which classes get confused, and why?
- Why must clips from one recording stay in one split?
