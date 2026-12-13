# Pitch Analysis, Channel Models and Robustness Testing

All code for this part is written in Python (NumPy, SciPy, Matplotlib) and lives in the `shammas/` folder. Spectrograms come from the same `sns_baig.extract_logmel` function used for training, and predictions come from the classifier in `rehan/classify.py`.

## 1. Pitch detection

Pitch is the perceived height of a sound and, for voiced speech and musical notes, corresponds to the fundamental frequency f0, the rate at which the waveform repeats. We implemented three detectors that all work frame by frame (40 ms frames, 10 ms hop) and search for f0 between 50 and 500 Hz, which is a lag range of 32 to 320 samples at fs = 16 kHz. A frame is marked unvoiced (no pitch) if its energy is below 5% of the loudest frame or if the detector's confidence is too low.

**Autocorrelation.** A periodic signal resembles a copy of itself shifted by one period T0. The autocorrelation r[k] = sum x[n] x[n+k] therefore has a peak at k = T0. We compute it through the FFT (inverse FFT of the power spectrum), normalise by r[0], and take the first peak that reaches 90% of the highest one. Taking the first strong peak, and not the largest, avoids the "octave-down" error, because r[k] also peaks at 2 T0, 3 T0, and so on. A frame is voiced if the normalised peak exceeds 0.3. Then f0 = fs / k.

**Cepstrum.** Speech is the product, in the frequency domain, of a fast-changing harmonic structure (the vocal-cord excitation) and a slowly changing envelope (the vocal tract). The real cepstrum, c = IFFT(log |FFT(x)|), turns that product into a sum. The envelope stays near zero quefrency and the harmonics, which are evenly spaced by f0, give a peak at quefrency T0 = 1 / f0. This is why the cepstrum separates pitch from the vocal-tract shape. We pick the highest cepstral peak in the 32 to 320 sample range.

**Normalised cross-correlation (NCF).** This compares a segment with a shifted copy of the signal and divides by the energies of both, r[k] = <a, b_k> / sqrt(E_a E_b_k). The result lies in [-1, 1] and does not depend on loudness, so one clarity threshold (0.3) works for every frame.

### 1.1 Accuracy and robustness

The test signals have known f0: harmonic tones at 110, 220 and 440 Hz and a glide from 100 to 300 Hz (1 s each, 8 harmonics). White Gaussian noise was added at 30, 20, 10, 5 and 0 dB SNR (5 random trials per condition). A frame counts as a gross pitch error if it is unvoiced or its estimate is more than 20% from the true f0. The mean absolute error (MAE) is measured on the remaining correct frames. Values are averaged over the four signals.

| SNR | Autocorr. gross error | Cepstrum gross error | NCF gross error | Autocorr. MAE (Hz) | Cepstrum MAE (Hz) | NCF MAE (Hz) |
|---|---|---|---|---|---|---|
| clean | 0.0% | 4.6% | 0.0% | 1.57 | 2.40 | 1.75 |
| 30 dB | 0.0% | 2.6% | 0.0% | 1.57 | 2.36 | 1.75 |
| 20 dB | 0.0% | 5.4% | 0.0% | 1.57 | 2.58 | 1.76 |
| 10 dB | 0.0% | 17.8% | 0.0% | 1.75 | 2.95 | 1.88 |
| 5 dB | 0.0% | 38.6% | 0.2% | 2.51 | 3.37 | 2.44 |
| 0 dB | 0.3% | 75.2% | 11.4% | 3.82 | 4.46 | 3.30 |

![Pitch error against SNR for the three methods](../results/shammas/pitch_error_vs_snr.png)

Autocorrelation and NCF are accurate and robust: no gross errors down to 10 dB, and 0.3% and 11.4% at 0 dB. The cepstrum is the least robust (18% at 10 dB, 75% at 0 dB). The reason is that taking the logarithm of the spectrum gives equal weight to the noise floor and to the harmonics, so at low SNR the harmonic ripple that forms the cepstral peak is buried in noise. Autocorrelation works with power, which is dominated by the strong periodic components, and noise adds almost nothing to r[k] at k > 0 because white noise is uncorrelated with its own shifted copy.

### 1.2 Pitch of speech, music and noise

The detectors were applied to one 2 s test clip of each class.

| Class | Method | Voiced frames | Median f0 (Hz) | f0 standard deviation (Hz) |
|---|---|---|---|---|
| speech | autocorrelation | 76.6% | 179.8 | 91.9 |
| speech | cepstrum | 51.8% | 177.8 | 22.8 |
| speech | NCF | 79.7% | 175.8 | 82.3 |
| music | autocorrelation | 100% | 128.0 | 140.2 |
| music | cepstrum | 79.2% | 355.6 | 134.1 |
| music | NCF | 100% | 117.6 | 114.9 |
| noise | autocorrelation | 100% | 275.9 | 4.1 |
| noise | cepstrum | 20.8% | 271.2 | 38.4 |
| noise | NCF | 100% | 275.9 | 37.9 |

![f0 contours of a speech, a music and a noise clip](../results/shammas/pitch_contours.png)

Speech has median f0 near 178 Hz, inside the usual 85 to 255 Hz range of adult voices, with gaps (unvoiced frames) and a moving contour. Pitch does not separate the classes cleanly by itself, though. The air-conditioner clip was detected as 100% voiced at a constant 276 Hz, probably because of a tonal hum from its motor. The jazz clip is polyphonic (several notes at once), so the detectors disagree, and the cepstrum lands an octave or more above the other two. For this reason pitch is used here as an analysis tool, and the classifier relies on the log-mel spectrogram, which contains far more information than a single f0 value.

## 2. Pitch shifting

Two methods change the pitch by a number of semitones s, which multiplies the frequency by r = 2^(s/12).

**Resampling.** The signal is resampled to length N / r and played at the original rate. Every frequency is multiplied by r, but the clip also becomes r times shorter. Pitch and duration are tied together, exactly as when a recording is played at a different speed.

**Phase vocoder.** The signal is time-stretched by a factor r without changing its pitch, and then resampled by the same factor, so that the pitch moves and the duration returns to the original. The time stretch uses the short-time Fourier transform (1024-point Hann window, 256-sample analysis hop). Frames are placed at a different synthesis hop, and the phase of each frequency bin is advanced by the true frequency estimated from the phase difference between consecutive frames. This keeps the sinusoidal components coherent when the frames are moved.

We checked both methods with our own pitch detector. A 220 Hz harmonic tone shifted by +12 semitones should give 440 Hz.

| Signal | Method | Duration | Median f0 |
|---|---|---|---|
| 220 Hz tone (original) | none | 1.000 s | 219.2 Hz |
| 220 Hz tone, +12 st | resampling | 0.500 s | 444.4 Hz |
| 220 Hz tone, +12 st | phase vocoder | 1.000 s | 444.4 Hz |
| speech (original) | none | 2.00 s | 179.8 Hz |
| speech, -4 st | resampling | 2.52 s | 144.1 Hz |
| speech, -4 st | phase vocoder | 2.00 s | 145.5 Hz |
| speech, +4 st | resampling | 1.59 s | 223.8 Hz |
| speech, +4 st | phase vocoder | 2.00 s | 225.4 Hz |

![Spectrograms of a 220 Hz tone before and after a +12 semitone shift](../results/shammas/pitch_shift_demo.png)

Both methods raise the 220 Hz tone to about 444 Hz (the measured value is slightly above 440 Hz because of the detector's lag resolution). For speech, 4 semitones correspond to factors of 0.79 and 1.26, and the measured medians (144 / 146 Hz and 224 / 225 Hz) agree. Only the phase vocoder keeps the duration.

## 3. Channel models

To test robustness we pass each clip through a channel before feature extraction. SNR is defined from the average power of the clean signal, SNR = 10 log10(P_signal / P_noise), and the noise power is set from it.

**AWGN.** y[n] = x[n] + w[n], where w is white Gaussian noise. We measured the SNR actually produced for target values of 20, 10 and 0 dB and got 20.04, 10.00 and 0.00 dB.

**Rayleigh fading.** y[n] = h[n] x[n] + w[n]. The envelope h is the magnitude of a complex Gaussian number, h = |(a + jb) / sqrt(2)| with a, b independent N(0, 1). It models a received signal that is the sum of many scattered paths with no line of sight. Its probability density is p(h) = 2h exp(-h^2), and its mean power is E[h^2] = 1.

**Nakagami-m fading.** h = sqrt(g), where g is gamma distributed with shape m and scale 1/m, so that E[h^2] = 1. The parameter m controls the severity. With m = 1 the model is Rayleigh. Values of m above 1 give milder fading (a stronger direct path), and m = 0.5 is more severe than Rayleigh. The density is p(h) = 2 m^m h^(2m-1) exp(-m h^2) / Gamma(m).

![Histograms of generated fading envelopes against the theoretical densities](../results/shammas/fading_pdfs.png)

The histograms of 200,000 generated samples follow the theoretical curves, and the measured mean power was 1.003, 1.002, 0.997 and 1.001 for m = 0.5, 1, 2 and 4.

**Block fading.** A new fading value is drawn for every block of 320 samples (20 ms) and the gain is interpolated linearly in between, so that it changes slowly compared with the speech signal and has no sudden jumps. This is our modelling assumption: the brief only says "noise models (e.g. Rayleigh, Nakagami-m)", and we interpret them as fading envelopes multiplying the signal, followed by additive noise at the stated SNR. One side effect is that interpolation averages neighbouring values and lowers the mean power of the applied gain to 0.93 for Rayleigh and 0.96 for Nakagami m = 2 (a loss of about 0.3 dB). The same generator was used to create the training data and the test data, so the comparison between models is not affected.

## 4. Robustness results

We tested both classifiers on the 455 test clips for six channels (AWGN, Rayleigh, Nakagami m = 0.5, 1, 2, 4) at SNR values of 20, 10, 5, 0 and -5 dB. For every condition the channel was applied to the preprocessed clip, the log-mel spectrogram was computed, and all 455 spectrograms were classified. One random seed was used. The full table of 72 results (with per-class accuracy) is in `results/shammas/robust_results.csv`.

| Channel | No added noise | 20 dB | 10 dB | 5 dB | 0 dB | -5 dB |
|---|---|---|---|---|---|---|
| **Clean-trained model** | | | | | | |
| AWGN | 97.8% | 95.8% | 24.8% | 15.8% | 15.6% | 15.6% |
| Rayleigh | 97.8% | 97.1% | 23.7% | 15.8% | 15.6% | 15.6% |
| Nakagami m = 0.5 | 93.2% | 94.1% | 25.1% | 15.8% | 15.6% | 15.6% |
| Nakagami m = 1 | 97.6% | 96.9% | 23.5% | 15.8% | 15.6% | 15.6% |
| Nakagami m = 2 | 97.6% | 96.5% | 23.7% | 15.8% | 15.6% | 15.6% |
| Nakagami m = 4 | 98.0% | 95.8% | 23.5% | 15.8% | 15.6% | 15.6% |
| **Channel-trained model** | | | | | | |
| AWGN | 98.0% | 97.8% | 96.5% | 95.4% | 90.3% | 36.3% |
| Rayleigh | 97.4% | 96.3% | 95.2% | 93.8% | 89.5% | 37.1% |
| Nakagami m = 0.5 | 91.4% | 90.8% | 89.7% | 88.8% | 86.4% | 32.1% |
| Nakagami m = 1 | 97.6% | 97.1% | 95.2% | 93.4% | 88.8% | 35.4% |
| Nakagami m = 2 | 98.0% | 98.2% | 96.3% | 94.7% | 90.5% | 37.8% |
| Nakagami m = 4 | 98.5% | 98.2% | 96.7% | 94.3% | 91.0% | 37.1% |

![Accuracy against SNR for both models and every channel](../results/shammas/robust_accuracy_vs_snr.png)

The clean-trained model is accurate at 20 dB but collapses between 20 and 10 dB, and from 5 dB downward its accuracy is 15.6%, which is exactly the share of noise clips (71 of 455). It labels every clip as noise: added noise fills the quiet mel bands, so speech and music acquire the flat, high-energy spectrum that the model learned to call noise.

The channel-trained model, trained on a mix of clean clips and clips that went through random channels at 0 to 20 dB, keeps over 95% on AWGN and Rayleigh at 10 dB and about 90% at 0 dB. This is the main result of the test: training on the kinds of degradation expected at test time removes the failure, with little change in clean accuracy (97.8% to 98.0% on AWGN). The channel type matters much less than the SNR. Fading changes accuracy by only a few points compared with AWGN at the same SNR, and the most severe fading (m = 0.5) costs about 5 to 9 points, mostly because deep fades in a block can wipe out part of a clip. Both models fail at -5 dB, which is outside the training range of 0 to 20 dB.

Confusion matrices at 5 dB (Rayleigh and AWGN, for both models) are in `results/shammas/`.

![Confusion matrix of the channel-trained model under Rayleigh fading at 5 dB](../results/shammas/robust_confusion_mlp_model_channel_Rayleigh_5dB.png)

## 5. Demonstration

The script `shammas/run_demo.py` classifies six test clips (two speech, two music, two noise) twice: as they are, and after Rayleigh fading at 5 dB SNR. For each condition it shows the waveform, the spectrogram and the autocorrelation pitch contour, and prints the predicted class with its probability. With `--play` it also plays the audio.

| Model | Clean clips correct | Faded clips (Rayleigh 5 dB) correct |
|---|---|---|
| Clean-trained | 6 of 6 | 2 of 6 (both noise clips only) |
| Channel-trained | 6 of 6 | 6 of 6 |

![Demo figure for a speech clip with the clean-trained model](../results/shammas/demo_clean/demo_libri_6930_00047_c003.png)

![Demo figure for the same clip with the channel-trained model](../results/shammas/demo_channel/demo_libri_6930_00047_c003.png)

The same speech clip under the same fading is labelled noise by the clean-trained model and speech by the channel-trained one. The spectrogram of the faded signal shows the added noise filling the gaps between the speech components, and the pitch contour of the faded signal becomes ragged.

## 6. Conclusion and future work

We implemented three pitch detectors and compared them. Autocorrelation and normalised cross-correlation were the most accurate and robust, and the cepstrum degraded fastest in noise. We also implemented pitch shifting by resampling and by phase vocoder, and confirmed that resampling changes the duration while the phase vocoder keeps it. AWGN, Rayleigh and Nakagami-m channels were implemented and validated against their theoretical densities. A classifier trained only on clean audio loses almost all its accuracy at 10 dB SNR or below, while the same network trained on channel-affected clips stays above 95% at 10 dB and about 90% at 0 dB for all six channels.

Limitations: the three classes come from three different datasets, so some of the accuracy may come from recording differences. The fading is a simple block model with interpolation, not a model of a physical channel with Doppler and delay spread, and the results come from one random seed per condition. The pitch comparison used synthetic tones and only one real clip per class. Future work could add recorded noise from real environments, test other fading parameters, average over several seeds, and use a model that also looks at how the spectrum changes over time (for example the convolutional network, which was more accurate on clean audio).
