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
| Training / validation / test clips | 4208 (with augmentation) / 430 / 455 |
| Training class counts (speech, music, noise) | 2002, 1470, 736 |
| Optimiser | Adam, learning rate 0.001 |
| Batch size | 32 |
| Stopping | early stopping on validation loss, patience 20, at most 200 epochs |
| Random seed | 0 |

The 2,989 original clips come from 837 recordings. Every recording belongs to only one split, so the test set contains no other pieces of a training recording. Training stopped at epoch 30 and the saved model is the one with the lowest validation loss.

Overfitting means the model fits the training clips better than new ones. It is visible when training loss keeps falling while validation loss stops falling or rises. Early stopping and dropout limit it.

![Training curves of the MLP](../results/rehan/mlp_training.png)

## 6. Results on the test set
| Class | Precision | Recall | F1 | Clips |
|---|---|---|---|---|
| speech | 1.000 | 1.000 | 1.000 | 219 |
| music | 0.994 | 0.982 | 0.988 | 165 |
| noise | 0.959 | 0.986 | 0.972 | 71 |

Accuracy is 99.1% (451 of 455) and macro F1 is 0.987. Precision is the share of clips predicted as a class that really belong to it. Recall is the share of clips of a class that were found.

![Test confusion matrix of the MLP](../results/rehan/mlp_confusion.png)

All four errors are between music and noise. Three jazz clips (from two recordings) were predicted as noise, and one air-conditioner clip was predicted as music. A likely reason is that quiet or sparse passages have a flat, noise-like spectrum, while a steady machine hum has tonal lines like a held note. Speech was never confused.

## 7. Comparison with other models
| Model | Input | Test accuracy | Macro F1 |
|---|---|---|---|
| MLP on band statistics (chosen) | 128 values from the log-mel | 99.1% | 0.987 |
| CNN, 3 convolution blocks (23,715 parameters) | full 64 x 198 log-mel | 98.7% | 0.979 |
| MLP on handcrafted features | 45 values (ZCR, RMS, energy, MFCC statistics) | 97.4% | 0.961 |

The CNN learns small 2-D filters that slide over the spectrogram, which is a 2-D version of the convolution sum. It can use local time-frequency patterns, but it did not do better here. We chose the band-statistics MLP because it is about five times smaller, trains quickly and is easy to explain. The gap between the first two models is only two test clips, so it does not show that one is really more accurate.

## 8. Limitations
The three classes come from different datasets (LibriSpeech, GTZAN and UrbanSound8K). The model may partly learn differences between the sources, such as recording conditions, and not only between speech, music and noise. The high accuracy should not be expected on recordings from other sources. The noise class is also the smallest.

## 9. Channel-trained model
*To be completed after training on the channel-affected training set (train_channel.mat).*

## 10. System design
Signal processing and classification are separated by a file interface. The MATLAB side produces log-mel spectrograms in a .mat file and calls a Python program, which returns class probabilities in a CSV file. Many clips are sent in one call because starting Python takes a few seconds. The feature files used for the results above were generated with a Python copy of the MATLAB feature code, because MATLAB was not available on the machine that built the dataset.
