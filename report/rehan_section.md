# Audio Classification with a Neural Network

## 1. Task
Each 2 s clip is assigned to one of three classes: speech, music or noise. The input is the 64 x 198 log-mel spectrogram (64 mel bands, 198 frames of 25 ms taken every 10 ms).

## 2. Why log-mel input
The raw waveform has 32,000 samples, and its exact values change with a small time shift even when the sound is the same. The spectrogram shows how energy is spread over frequency and time. The mel scale spaces the bands roughly as human hearing does, and the logarithm compresses the large range of signal power.

## 3. Features: band statistics
For each mel band we take the mean and the standard deviation over the 198 frames, giving 128 numbers per clip.

- The mean describes the average spectral shape (where the energy sits).
- The standard deviation describes how much each band changes over time. Speech switches on and off at the syllable rate, while steady noise such as an air conditioner changes little.

This discards the order of the frames, which makes the model simple and insensitive to time shifts, but it cannot use rhythm or melody.

Each of the 128 features is standardised, z = (f - mean) / std, using the mean and standard deviation of the training set only. Using validation or test clips here would leak information into training. The same values are stored with the model and reused at prediction time.

## 4. Network
A multilayer perceptron (MLP) with one hidden layer.

| Layer | Output size | Parameters |
|---|---|---|
| Input (standardised band statistics) | 128 | 0 |
| Linear + ReLU | 32 | 4128 |
| Dropout (p = 0.3, training only) | 32 | 0 |
| Linear | 3 | 99 |
| Softmax | 3 | 0 |
| **Total** | | **4227** |

- Hidden layer: h = ReLU(W1 z + b1), with ReLU(a) = max(0, a). Without this non-linearity the two layers would reduce to a single linear map.
- Output: o = W2 h + b2, and softmax p_k = exp(o_k) / sum_j exp(o_j), which gives three probabilities that add to 1.
- Loss: weighted cross-entropy, L = -w_y log(p_y), where y is the true class. The weight w_k = N / (3 N_k) makes the smaller classes (mainly noise) count more.

## 5. Training
| Item | Value |
|---|---|
| Training / validation / test clips | 4204 (with augmentation) / 430 / 455 |
| Training class counts (speech, music, noise) | 2002, 1466, 736 |
| Optimiser | Adam, learning rate 0.001 |
| Batch size | 32 |
| Stopping | early stopping on validation loss, patience 20, at most 200 epochs |
| Random seed | 0 |

The 2,989 original clips come from 837 recordings. Every recording belongs to only one split, so the test set contains no other pieces of a training recording. Training stopped at epoch 38 and the saved model is the one with the lowest validation loss.

Overfitting means the model fits the training clips better than new ones. It is visible when training loss keeps falling while validation loss stops falling or rises. Early stopping and dropout limit it.

![Training curves of the MLP](../results/rehan/mlp_training.png)

## 6. Results on the test set
| Class | Precision | Recall | F1 | Clips |
|---|---|---|---|---|
| speech | 0.995 | 1.000 | 0.998 | 219 |
| music | 1.000 | 0.945 | 0.972 | 165 |
| noise | 0.886 | 0.986 | 0.933 | 71 |

Accuracy is 97.8% (445 of 455) and macro F1 is 0.968. Precision is the share of clips predicted as a class that really belong to it. Recall is the share of clips of a class that were found.

![Test confusion matrix of the MLP](../results/rehan/mlp_confusion.png)

Nine of the ten errors are jazz clips predicted as noise. The tenth is a gunshot clip predicted as speech. A likely reason for the jazz errors is that quiet or sparse passages have a flat, noise-like spectrum, and band statistics cannot use the melody over time. No speech clip was missed.

## 7. Comparison with other models
| Model | Input | Test accuracy | Macro F1 |
|---|---|---|---|
| MLP on band statistics (chosen) | 128 values from the log-mel | 97.8% | 0.968 |
| CNN, 3 convolution blocks (23,715 parameters) | full 64 x 198 log-mel | 99.3% | 0.990 |
| MLP on handcrafted features | 45 values (ZCR, RMS, energy, MFCC statistics) | 94.5% | 0.920 |

The CNN learns small 2-D filters that slide over the spectrogram, which is a 2-D version of the convolution sum. Because it can use local time-frequency patterns, it was the most accurate model on clean audio (452 of 455 clips against 445). We still chose the band-statistics MLP because it is about five times smaller, trains quickly and is easy to explain, and accepted the loss of 1.5 percentage points.

## 8. Limitations
The three classes come from different datasets (LibriSpeech, GTZAN and UrbanSound8K). The model may partly learn differences between the sources, such as recording conditions, and not only between speech, music and noise. The high accuracy should not be expected on recordings from other sources. The noise class is also the smallest.

## 9. Effect of noise and fading
Each test clip was passed through a channel before feature extraction. Two models with the same network are compared: one trained on clean clips, and a channel-trained one that uses the clean training clips plus a second copy of each original clip passed through a random channel (AWGN, Rayleigh or Nakagami-m, 0 to 20 dB SNR).

- AWGN adds white Gaussian noise at the chosen signal-to-noise ratio (SNR).
- Rayleigh and Nakagami-m also multiply the signal by a slowly varying random gain (fading) before the noise is added. Nakagami-m with m = 1 is Rayleigh fading, and m = 0.5 is more severe.

| Channel | Test SNR | Clean-trained | Channel-trained |
|---|---|---|---|
| AWGN | no added noise | 97.8% | 98.0% |
| AWGN | 20 dB | 95.8% | 97.8% |
| AWGN | 10 dB | 24.8% | 96.5% |
| AWGN | 0 dB | 15.6% | 90.3% |
| Rayleigh | 20 dB | 97.1% | 96.3% |
| Rayleigh | 10 dB | 23.7% | 95.2% |
| Rayleigh | 0 dB | 15.6% | 89.5% |
| Nakagami m = 0.5 | 20 dB | 94.1% | 90.8% |
| Nakagami m = 0.5 | 10 dB | 25.1% | 89.7% |
| Nakagami m = 0.5 | 0 dB | 15.6% | 86.2% |

The clean-trained model fails at 10 dB and below: added noise raises the quiet mel bands, so speech and music look like the noise class, and the accuracy falls to the share of noise clips in the test set (15.6%). Training on channel-affected clips largely removes this failure while keeping the clean accuracy. At 20 dB with fading it can be slightly lower than the clean-trained model.

## 10. System design
Signal processing and classification are separated by a file interface. The MATLAB side produces log-mel spectrograms in a .mat file and calls a Python program, which returns class probabilities in a CSV file. Many clips are sent in one call because starting Python takes a few seconds. The dataset, features and results above were all produced with the Python version of the feature code, because MATLAB was not available on the machine that built the dataset.
