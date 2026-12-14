# 1. OBJECTIVE
The goal of this project is to build a system that listens to a 2 second audio clip and decides whether it contains speech, music or noise, and to test how well that decision holds up under noisy and fading channels. The objectives are:
- To study the structure of audio signals, with attention to pitch and mel-frequency cepstral coefficients (MFCCs).
- To collect public audio data and preprocess it with digital filters, and to measure zero-crossing rate, root mean square value and energy.
- To implement pitch detection by more than one method, compare the methods for accuracy and robustness, and shift pitch.
- To classify clips into speech, music and noise with a neural network.
- To test the system under additive white Gaussian noise (AWGN), Rayleigh fading and Nakagami-m fading.
- To document the work and demonstrate it on sample signals.

## 1.1 The system at a glance
Every clip goes through the same chain. The audio is resampled and band-pass filtered, converted into a log-mel spectrogram, summarised band by band, and passed to a small neural network that outputs one probability for each class. Pitch analysis is a separate study of the same signals, and the channel models sit between the clean clip and the feature extraction when the system is tested.

{{diagram}}

| Folder | Contents |
|---|---|
| baig/py | data collection, preprocessing, filters, features, augmentation |
| shammas | pitch detection and shifting, channel models, robustness tests, demo |
| rehan | classifier, training, evaluation, command-line tool |
| models | trained networks: mlp_model.pt, mlp_model_channel.pt and mlp_model_mic.pt |
| results | figures and tables produced by the scripts |

All code is written in Python with NumPy, SciPy, PyTorch, scikit-learn and Matplotlib.

# 2. THEORY IN BRIEF
## 2.1 Sound and its digital form
Sound is a pressure wave. A microphone turns it into a voltage x(t), and sampling turns that into a sequence x[n] = x(n/fs). The sampling theorem states that a signal can be recovered from its samples only if fs is more than twice its highest frequency. Frequencies above fs/2 fold back into the lower band (aliasing) and cannot be removed afterwards. We use fs = 16 kHz, which keeps content up to 8 kHz. This covers the formants of speech and most of the useful detail for telling the three classes apart. Whenever audio has a higher rate, it is low-pass filtered before it is down-sampled.

## 2.2 The three classes
- **Speech** alternates between voiced sounds, produced by vibrating vocal folds with a fundamental frequency of about 85 to 255 Hz, unvoiced sounds that are noise-like, and short pauses. Its loudness rises and falls at the syllable rate of a few times per second.
- **Music** is made of notes. A note has a steady fundamental frequency and harmonics at multiples of it, and it lasts long enough to appear as horizontal lines in a spectrogram. Several notes can sound together.
- **Noise**, such as an air conditioner, drilling or traffic, usually spreads its energy over a wide band and changes little in character over time, although machines can add steady tones.

## 2.3 Source-filter model of speech
Speech can be modelled as an excitation e[n] (periodic pulses for voiced sounds, random noise for unvoiced ones) passed through the vocal tract with impulse response h[n]:

{{eq: s[n] = e[n] * h[n] }}

The excitation decides the pitch. The vocal tract decides the spectral envelope, whose peaks are the formants. Cepstral analysis separates the two, and this is why both pitch detection and MFCCs rely on it.

## 2.4 Digital filters
A filter changes the balance of frequencies in a signal. A low-pass filter keeps frequencies below a cutoff, a high-pass filter keeps those above it, and a band-pass filter keeps a range. An infinite impulse response (IIR) filter obeys a difference equation that feeds back past outputs:

{{eq: y[n] = \sum_{k=0}^{M} b_k x[n-k] - \sum_{k=1}^{N} a_k y[n-k] }}

A finite impulse response (FIR) filter has no feedback terms. An IIR filter reaches a sharp cutoff with far fewer coefficients than an FIR filter, but its phase is not linear. We use Butterworth IIR filters, which have no ripple in the passband, with magnitude

{{eq: |H(j\Omega)|^2 = \frac{1}{1 + (\Omega/\Omega_c)^{2N}} }}

The phase problem is removed by filtering the signal forwards and then backwards. The two phase shifts cancel, and the magnitude response is applied twice.

## 2.5 Framing, windowing and the short-time Fourier transform
Audio changes with time, so one Fourier transform of a whole clip would hide when things happen. The signal is cut into short frames in which it is nearly stationary. We use frames of 400 samples (25 ms) that start every 160 samples (10 ms). A 2 s clip of 32000 samples therefore gives

{{eq: T = 1 + \lfloor (32000 - 400)/160 \rfloor = 198 }}

frames. Cutting a frame abruptly spreads energy into neighbouring frequencies (spectral leakage), so each frame is multiplied by a Hamming window that tapers its ends:

{{eq: w[n] = 0.54 - 0.46 \cos (2 \pi n / L) }}

Each windowed frame is transformed with a 512-point FFT, which gives 257 frequency points from 0 to 8 kHz. The squared magnitude is the power spectrum.

## 2.6 Mel scale and log-mel spectrogram
People hear pitch differences more finely at low frequencies than at high ones. The mel scale models this:

{{eq: m = 2595 \log_{10} (1 + f/700) }}

We place 64 triangular filters evenly on the mel scale. Each one adds up the power in its band, so 257 frequency points become 64 band energies. The logarithm compresses the large range of signal power, roughly as loudness perception does. A small constant prevents log 0:

{{eq: S[b,t] = \log ( \sum_k M_b[k] P[k,t] + 10^{-6} ) }}

The result is a 64 by 198 image of the clip, with frequency on one axis and time on the other.

## 2.7 Mel-frequency cepstral coefficients
The MFCCs are the discrete cosine transform of the log-mel values of one frame:

{{eq: c_i = \sqrt{2/M} \sum_{j=1}^{M} S_j \cos ( \pi i (2j-1) / 2M ) }}

with the i = 0 term scaled by a further 1/√2. The cosine transform reduces the correlation between neighbouring bands and gathers the smooth shape of the spectrum into the first few numbers, so 13 coefficients describe the spectral envelope. Before the MFCCs are computed, a pre-emphasis filter y[n] = x[n] − 0.97 x[n−1] raises the weaker high frequencies. Delta coefficients are the rate of change of each MFCC from frame to frame.

## 2.8 Time-domain features
The **zero-crossing rate** counts how often the waveform changes sign inside a frame. It is high for hiss-like sounds and low for low-pitched periodic ones. **Energy** and **root mean square** value measure loudness:

{{eq: E = \sum_{n=0}^{L-1} x^2[n] \quad\quad RMS = \sqrt{E/L} }}

# 3. TASK 1: LITERATURE REVIEW
## Aim
To review how audio is described for classification and how pitch is determined.

## Findings
**Speech and music discrimination.** Early systems used small sets of hand-designed features. Scheirer and Slaney combined features such as zero-crossing statistics, spectral centroid and the modulation of energy near 4 Hz, the syllable rate of speech, and showed that several simple features together separate speech from music well. Tzanetakis and Cook used timbre, rhythm and pitch features to classify music genres, and released the collections usually called GTZAN.

**Mel-frequency cepstral coefficients.** Davis and Mermelstein compared representations of speech for recognition and found that cepstral coefficients computed on a mel-spaced filterbank performed best. MFCCs have since become a standard compact description of the spectral envelope. Neural classifiers often use the log-mel spectrogram directly, without the final cosine transform, because the network can learn its own combinations of bands.

**Pitch determination.** Rabiner studied autocorrelation for pitch detection: a periodic signal has strong autocorrelation at lags equal to its period. Noll proposed the cepstrum, where the evenly spaced harmonics of a voiced sound appear as a single peak at the pitch period. Normalised cross-correlation divides by the energy of the compared segments so that loudness changes do not move the decision threshold. The main error of all these methods is choosing twice or half the true period.

**Data for environmental sound.** Salamon, Jacoby and Bello released UrbanSound8K with ten classes of urban sound. It contains no clean speech or music, so it was combined with other collections.

## What we took from it
We describe clips with a log-mel representation, keep the classical features (ZCR, RMS, energy, MFCC) for analysis and for a baseline model, and compare three pitch detectors based on the three ideas above.

# 4. TASK 2: DATA COLLECTION AND PREPROCESSING
## Aim
To assemble a labelled dataset of 2 s clips and clean the signals with digital filters.

## Sources
| Class | Source | Notes |
|---|---|---|
| speech | LibriSpeech | read English speech |
| music | GTZAN music collection | 30 s excerpts from several genres |
| noise | UrbanSound8K | air conditioner, car horn, drilling, engine idling, jackhammer, siren, gun shot, dog bark |

The classes street_music and children_playing were left out of UrbanSound8K, because they sound like music and speech and would contaminate the noise class.

## Procedure
- Each recording is converted to mono, resampled to 16 kHz, band-pass filtered and peak normalised.
- The recording is cut into non-overlapping 2 s clips. A clip with an RMS value below 0.01 is treated as silent and dropped.
- Whole recordings, not single clips, are assigned to training (70%), validation (15%) or test (15%). Clips from one recording share a speaker, instruments and background. If they appeared in both training and test, the test score would measure memory instead of generalisation.

| Split | Speech | Music | Noise | Total |
|---|---|---|---|---|
| train | 1001 | 733 | 368 | 2102 |
| validation | 208 | 150 | 72 | 430 |
| test | 219 | 165 | 71 | 455 |
| all | 1428 | 1048 | 511 | 2987 |

The clips come from 837 recordings. Noise is the smallest class, which is handled during training with class weights.

## Preprocessing chain
The same function prepares every clip, both for training and for testing:
- **Mono:** stereo channels are averaged.
- **Resampling to 16 kHz:** polyphase resampling with an anti-aliasing low-pass filter.
- **Band-pass filter 50 Hz to 7.5 kHz:** a Butterworth design of order 4 (the band-pass transformation doubles the number of poles), applied forwards and backwards. The lower edge removes mains hum, rumble and any constant offset. The upper edge stays below the 8 kHz limit.
- **Peak normalisation** to 0.95, so that recording level does not decide the class.
- **Padding or trimming** to exactly 32000 samples.

Clips are filtered once when the recordings are cut and once more when features are computed. The second pass changes little and is the same for every split.

## Code
{{code: baig/py/sns_baig.py : preprocess, _bandpass, _resample_poly}}

## Output
{{fig: results/baig/filters_bp.png | Magnitude and one-pass phase of the band-pass filter}}

{{fig: results/baig/filters_lp.png | Magnitude and phase of the 7.5 kHz low-pass filter}}

{{fig: results/baig/filters_hp.png | Magnitude and phase of the 50 Hz high-pass filter}}

{{fig: results/baig/before_after_spec.png | A speech clip with added 25 Hz rumble and a 7.8 kHz tone, before and after band-pass filtering}}

## Explanation
The magnitude plots show a flat passband and a gradual fall below 50 Hz. The edge at 7.5 kHz looks very steep because it is close to 8 kHz, where the digital filter must reach zero gain. In the last figure the low-frequency swing disappears from the waveform, and the two added components disappear from the spectrogram, while the speech between them is unchanged. Low-pass and high-pass filters were studied separately, and the band-pass filter that combines their two cutoffs is the one used in the system.

# 5. TASK 3: FEATURE EXTRACTION AND AUGMENTATION
## Aim
To turn each clip into numbers that describe it: ZCR, RMS, energy, MFCCs and the log-mel spectrogram.

## Procedure
- Frame the clip into 198 windowed frames.
- For each frame compute ZCR, RMS and energy, and after pre-emphasis the 13 MFCCs and their deltas.
- Summarise each clip in a vector of 45 numbers: mean and standard deviation of ZCR, RMS and energy (6), mean and standard deviation of the 13 MFCCs (26), and the mean of the 13 delta series (13).
- Compute the 64 by 198 log-mel spectrogram, which is the input of the classifier.
- For the training split only, make one altered copy of each clip.

| Augmentation | Change | Purpose |
|---|---|---|
| gain | level changed by up to ±6 dB | independence from recording level |
| time shift | circular shift by up to 0.5 s | independence from position in the clip |
| noise | white noise at 20 to 30 dB SNR | tolerance to mild noise |
| pitch | ±2 semitones, speech and music only | variety of voices and keys |
| stretch | time scale 0.9 to 1.1 | variety of speed |

## Code
{{code: baig/py/sns_baig.py : melbank, _power_spectrogram, extract_logmel}}

{{code: baig/py/sns_baig.py : _mfcc_chain, extract_features}}

{{code: baig/py/sns_baig.py : augment}}

## Output
{{fig: results/baig/examples_per_class.png | One test clip of each class: waveform, log-mel spectrogram and MFCCs 2 to 13}}

{{fig: results/baig/features_boxplots.png | Clip-level features by class for the validation and test clips}}

## Explanation
In the examples, speech shows bursts separated by pauses and curved harmonic lines, music shows stacked horizontal lines that change from note to note, and the noise clip looks almost the same from start to end, with a few steady lines from the machine. The boxplots show that the mean of the first coefficient, which follows overall log energy, and the RMS value separate speech from the other two classes well. Speech has the lowest RMS because of its pauses and, in this dataset, the highest mean zero-crossing rate. Music and noise overlap in every single feature, so no one number can separate them, which is why a classifier that combines many is needed.

# 6. TASK 4: PITCH DETECTION AND PITCH SHIFTING
## Aim
To estimate the fundamental frequency f0 with three methods, compare their accuracy and robustness, and shift the pitch of a signal by two methods.

## Procedure
All detectors work on 40 ms frames every 10 ms and search from 50 to 500 Hz, which is a lag of 320 down to 32 samples. A frame quieter than 5% of the loudest frame, or with low confidence, is marked unvoiced.

**Autocorrelation.** A periodic signal matches itself when shifted by one period:

{{eq: r[k] = \sum_n x[n] x[n+k] }}

It is computed through the FFT and divided by r[0]. The first local peak that reaches 90% of the highest peak is taken, which avoids picking two periods instead of one. A frame is voiced if the peak exceeds 0.3, and f0 = fs/k.

**Cepstrum.** The real cepstrum turns the product of excitation and vocal-tract envelope in the spectrum into a sum:

{{eq: c[q] = IFFT( \log |FFT(x)| ) }}

The envelope stays near q = 0, and the harmonics produce a peak at the pitch period. The highest peak in the search range is chosen.

**Normalised cross-correlation (NCF).** A segment is compared with shifted copies of the signal and divided by the energies of both:

{{eq: r[k] = \frac{<a, b_k>}{\sqrt{E_a E_{b_k}}} }}

The value lies between −1 and 1 whatever the loudness, so one threshold works for all frames.

**Pitch shifting** by s semitones multiplies frequencies by r = 2^(s/12). Resampling the signal to 1/r of its length and playing it at the original rate does this, but also changes the duration. The phase vocoder first stretches the signal in time by r without changing its pitch, and then resamples it back to the original length. The stretch moves short-time Fourier frames to new positions and advances the phase of each frequency bin by the frequency measured between neighbouring frames, so that the sinusoids stay continuous.

## Code
{{code: shammas/detect_pitch.py : _first_peak, detect_pitch}}

{{code: shammas/shift_pitch.py : time_stretch, shift_pitch}}

## Output
The test signals have a known f0: harmonic tones at 110, 220 and 440 Hz and a glide from 100 to 300 Hz, with white noise added in five trials per level. A gross pitch error is a frame marked unvoiced or more than 20% away from the true value. The mean absolute error (MAE) is measured over the remaining frames.

{{pitchtable}}

{{fig: results/shammas/pitch_error_vs_snr.png | Gross pitch error and mean absolute error against SNR}}

{{fig: results/shammas/pitch_contours.png | f0 contours of a speech, a music and a noise clip}}

| Signal | Method | Duration | Median f0 |
|---|---|---|---|
| 220 Hz tone, original | none | 1.00 s | 219.2 Hz |
| 220 Hz tone, +12 semitones | resampling | 0.50 s | 444.4 Hz |
| 220 Hz tone, +12 semitones | phase vocoder | 1.00 s | 444.4 Hz |
| speech, original | none | 2.00 s | 179.8 Hz |
| speech, −4 semitones | resampling | 2.52 s | 144.1 Hz |
| speech, −4 semitones | phase vocoder | 2.00 s | 145.5 Hz |
| speech, +4 semitones | resampling | 1.59 s | 223.8 Hz |
| speech, +4 semitones | phase vocoder | 2.00 s | 225.4 Hz |

{{fig: results/shammas/pitch_shift_demo.png | Spectrograms of a 220 Hz tone before and after a +12 semitone shift}}

## Explanation
Autocorrelation and NCF make no gross errors down to 10 dB. At 0 dB autocorrelation is still below 1%, while NCF rises to about 11%. The cepstrum is the weakest: the logarithm gives the noise floor between harmonics the same weight as the harmonics, so the ripple that forms the cepstral peak is lost in noise. White noise, in contrast, adds almost nothing to the autocorrelation at non-zero lags.

On real clips, speech has a median f0 near 178 Hz with gaps at unvoiced sounds. The air-conditioner clip is reported as voiced at a constant 276 Hz because of its motor hum, and the jazz clip, with several notes at once, makes the methods disagree. Pitch alone therefore cannot separate the classes, and the classifier uses the spectrum instead.

Both shifting methods move the 220 Hz tone to about 444 Hz (the small excess over 440 Hz comes from the whole-sample lag resolution). Only the phase vocoder keeps the duration.

# 7. TASK 5: AUDIO CLASSIFICATION
## Aim
To classify each clip as speech, music or noise with a neural network.

## Band statistics as input
For each of the 64 mel bands, the mean and the standard deviation over the 198 frames are computed, giving 128 numbers. The means describe where in frequency the energy sits. The standard deviations describe how much each band changes with time: large for speech, which switches on and off, and small for a steady machine. The order of the frames is discarded, so the model is not affected by where in the clip a sound occurs, but it cannot use rhythm or melody.

Each number is standardised with the mean and standard deviation of the training set only, z = (f − mean)/std. Using test clips for this would leak information about them into the model. The two vectors are saved with the model and reused at prediction time.

## The network
A multilayer perceptron with one hidden layer:

{{eq: h = max(0, W_1 z + b_1) \quad\quad o = W_2 h + b_2 }}

{{eq: p_k = \frac{e^{o_k}}{\sum_j e^{o_j}} }}

| Layer | Output size | Parameters |
|---|---|---|
| input, standardised band statistics | 128 | 0 |
| linear + ReLU | 32 | 4128 |
| dropout, p = 0.3 (training only) | 32 | 0 |
| linear | 3 | 99 |
| softmax | 3 | 0 |
| total |  | 4227 |

The ReLU function max(0, a) makes the network non-linear; without it the two layers would act as one matrix multiplication. Softmax turns the three outputs into probabilities that add to 1.

## Training
The loss is the weighted cross-entropy of the true class y:

{{eq: L = - w_y \log p_y \quad\quad w_k = N / (3 N_k) }}

The weights make errors on the smaller classes, mainly noise, count more. The Adam optimiser updates the weights using the gradient of this loss computed on batches of 32 clips.

| Setting | Value |
|---|---|
| training clips (with augmented copies) | 4204 |
| validation / test clips | 430 / 455 |
| learning rate | 0.001 |
| batch size | 32 |
| stopping | when validation loss has not improved for 20 epochs |
| random seed | 0 |

Overfitting means fitting the training clips better than new ones. It shows when training loss keeps falling while validation loss does not. Early stopping keeps the weights from the best validation epoch, and dropout switches off random hidden units during training so that no single unit is relied upon.

## Code
{{code: rehan/sns_cnn/model.py : BandMLP}}

{{code: rehan/train.py : run, main}}

{{code: rehan/classify.py : predict}}

## Output
{{fig: results/rehan/mlp_training.png | Training and validation loss and accuracy}}

{{metrics: results/rehan/mlp_metrics.csv}}

{{fig: results/rehan/mlp_confusion.png | Test confusion matrix of the clean-trained network}}

## Explanation
The network labels 445 of 455 unseen clips correctly, an accuracy of 97.8%. Precision is the share of clips given a label that truly have it, recall is the share of clips of a class that were found, and F1 combines the two. Nine of the ten errors are jazz clips labelled as noise: quiet or sparse passages have a flat spectrum, and the band statistics cannot use the melody. The tenth is a gunshot labelled as speech. No speech clip was missed.

## Comparison with other models
| Model | Input | Test accuracy | Macro F1 |
|---|---|---|---|
| MLP on band statistics (chosen) | 128 values | 97.8% | 0.968 |
| CNN, three convolution blocks, 23715 parameters | 64 × 198 log-mel | 99.3% | 0.990 |
| MLP on handcrafted features | 45 values | 94.5% | 0.920 |

The convolutional network slides small learned filters over the spectrogram, a two-dimensional form of the convolution sum, and pools the results. It can use patterns in time, and it was the most accurate on clean audio. We chose the band-statistics network because it has about five times fewer parameters, trains quickly and can be explained completely, and we accepted a loss of 1.5 percentage points. The handcrafted features do worst because 45 numbers keep less of the spectrum than 128 band statistics.

## A test with our own microphone
The 455 test clips come from the same datasets as the training clips. To see what happens outside them, we recorded speech, music (played from a phone) and noise on a laptop microphone, and kept a separate 30 s recording of each class, 15 clips, for testing. Both networks above failed: they labelled every speech clip as music and every music clip as noise.

We then recorded about 2 minutes of speech, 7 minutes of music and 2 minutes of noise for training. These clips were added to the public training data, repeated so that the three classes had equal weight, both plain and passed through random channels.

| Network | Speech | Music | Noise | Total | Public test set |
|---|---|---|---|---|---|
| channel-trained | 0/15 | 0/15 | 15/15 | 15/45 | 98.0% |
| with microphone data | 14/15 | 8/15 | 9/15 | 31/45 | 96.0% |

The old network's noise score is not a real success, since it also called the music noise. Adding recordings from the microphone repairs speech, but music and noise are still often wrong, at a small cost on the public test set. Three training seeds gave 30 to 33 correct out of 45. The microphone test clips were looked at while we chose what data to add, so this is not a fully independent test. The conclusion is that the high accuracy above holds for audio like the training data, and not for any recording.

# 8. TASK 6: TESTING UNDER NOISE AND FADING
## Aim
To measure accuracy under AWGN, Rayleigh and Nakagami-m conditions at several signal-to-noise ratios, and to improve it.

## Channel models
The signal-to-noise ratio compares average powers:

{{eq: SNR = 10 \log_{10} (P_{signal} / P_{noise}) }}

**AWGN** adds white Gaussian noise: y[n] = x[n] + w[n].

**Rayleigh fading** also multiplies the signal by a random envelope h, y[n] = h[n] x[n] + w[n], where h is the magnitude of a complex Gaussian number. It models many reflected paths and no direct one:

{{eq: p(h) = 2h e^{-h^2} }}

**Nakagami-m fading** is a more general envelope, drawn as the square root of a gamma variable:

{{eq: p(h) = \frac{2 m^m}{\Gamma(m)} h^{2m-1} e^{-m h^2} }}

Both have unit mean power. m = 1 gives Rayleigh fading, m above 1 means milder fading and m = 0.5 is more severe. A new value of h is drawn every 20 ms and interpolated in between. The interpolation lowers the mean power of the applied gain to about 0.93 for Rayleigh. The brief names the distributions but not how to apply them, so treating them as fading envelopes followed by added noise is our assumption.

## Procedure
- Pass each of the 455 test clips through a channel, compute the log-mel spectrogram and classify it.
- Repeat for AWGN, Rayleigh and Nakagami m = 0.5, 1, 2 and 4 at 20, 10, 5, 0 and −5 dB, and with no added noise.
- Test two networks of the same design: one trained on clean clips, and one trained on the clean clips plus a second copy of each passed through a random channel at 0 to 20 dB.

## Code
{{code: shammas/apply_channel.py : fading_gain, apply_channel}}

## Output
{{fig: results/shammas/fading_pdfs.png | Generated fading envelopes against the theoretical densities}}

{{robusttable}}

{{fig: results/shammas/robust_accuracy_vs_snr.png | Accuracy against SNR for both networks and all channels}}

{{fig: results/shammas/robust_confusion_mlp_model_AWGN_5dB.png | Clean-trained network under AWGN at 5 dB}}

{{fig: results/shammas/robust_confusion_mlp_model_channel_Rayleigh_5dB.png | Channel-trained network under Rayleigh fading at 5 dB}}

## Explanation
The clean-trained network is accurate at 20 dB and collapses by 10 dB. From 5 dB downwards its accuracy is about 15.6%, the share of noise clips in the test set: it calls almost everything noise. Added noise fills the quiet mel bands, raising their means and flattening their changes over time, which is exactly how the network had learned to recognise noise. Fading without added noise costs it very little, so the noise is the cause.

The channel-trained network keeps above 95% at 10 dB on AWGN and Rayleigh and about 90% at 0 dB, with almost the same accuracy on clean audio. It is therefore the default model. The severe case m = 0.5 costs a few points more because deep fades wipe out parts of a clip. At −5 dB, outside the range used in training, it also fails.

## A further check with white noise
Here the noise is added to the recording before preprocessing, and the second network was trained with a white-noise copy of each clip.

{{noisetable}}

# 9. TASK 7: DEMONSTRATION
## Aim
To show the system working on sample sound signals.

## Procedure
- demo/classify_wav.py classifies any .wav file. It reads the file, converts it to mono floating point, splits it into 2 s pieces, classifies each and averages the probabilities.
- shammas/run_demo.py takes two test clips of each class, classifies them clean and after Rayleigh fading at 5 dB, and plots waveform, spectrogram and pitch.

## Code
{{code: demo/classify_wav.py : read, main}}

## Output
| Sample file | Result | Probability |
|---|---|---|
| speech_1.wav, speech_2.wav | speech | 1.00, 1.00 |
| music_1.wav, music_2.wav | music | 0.99, 0.91 |
| noise_1.wav, noise_2.wav | noise | 0.99, 1.00 |

| Network | Clean clips correct | Faded clips (Rayleigh, 5 dB) correct |
|---|---|---|
| clean-trained | 6 of 6 | 2 of 6 (the noise clips) |
| channel-trained | 6 of 6 | 6 of 6 |

{{fig: results/shammas/demo_clean/demo_libri_6930_00047_c003.png | Speech clip with the clean-trained network, clean and faded}}

{{fig: results/shammas/demo_channel/demo_libri_6930_00047_c003.png | The same clip with the channel-trained network}}

## Explanation
The same faded speech clip is labelled noise by the clean-trained network and speech by the channel-trained one. The sample files are a small illustration; the accuracy figures in Sections 7 and 8 are the real measurement.

## How to run the project
| Step | Command (from the project folder) |
|---|---|
| install | pip install -r rehan/requirements.txt |
| build features | python baig/py/build_features.py |
| build channel training set | python shammas/make_channel_trainset.py |
| train | python rehan/train.py |
| evaluate | python rehan/evaluate.py |
| robustness tests | python shammas/run_robustness.py |
| classify a file | python demo/classify_wav.py my_file.wav |
| classify a laptop microphone recording | python demo/classify_wav.py --mic my_file.wav |

The datasets and feature files are kept outside the source code because of their size.

# 10. LIMITATIONS AND FUTURE WORK
- Each class comes from a different dataset, so the network may partly learn recording conditions rather than speech, music and noise themselves. In our microphone test the accuracy was far lower, and adding recordings from that microphone only partly repaired it (Section 7).
- The noise class is the smallest.
- Band statistics ignore the order of frames. A network that keeps it, such as the convolutional one, is more accurate on clean audio.
- The fading model is a simple block model without Doppler or delay spread, and each condition was run with one random seed.
- The pitch comparison used synthetic tones, with only one real clip per class.

Future work would test on independently recorded audio, add real environmental noise in training, compare the convolutional network under the same channels and average results over several seeds.

# 11. CONCLUSION
A complete chain from raw audio to a decision between speech, music and noise was built and tested. Recordings from three public datasets were filtered, cut into 2987 clips and split by recording. Each clip is described by a log-mel spectrogram, and a network of 4227 parameters working on band statistics reaches 97.8% accuracy on unseen clean clips. It does not carry over to our own laptop microphone without training data from that microphone, and even then music remains weak. Autocorrelation and normalised cross-correlation were more robust pitch detectors than the cepstrum, and the phase vocoder shifted pitch without changing duration. The most important result is from the noise tests: a network trained only on clean audio fails at 10 dB, while the same network trained with channel-affected clips stays above 95% at 10 dB on AWGN and Rayleigh channels.

# REFERENCES
1. S. B. Davis and P. Mermelstein, "Comparison of parametric representations for monosyllabic word recognition in continuously spoken sentences," IEEE Trans. Acoust., Speech, Signal Process., vol. 28, no. 4, 1980.
2. L. R. Rabiner, "On the use of autocorrelation analysis for pitch detection," IEEE Trans. Acoust., Speech, Signal Process., vol. 25, no. 1, 1977.
3. A. M. Noll, "Cepstrum pitch determination," J. Acoust. Soc. Am., vol. 41, no. 2, 1967.
4. J. L. Flanagan and R. M. Golden, "Phase vocoder," Bell Syst. Tech. J., vol. 45, 1966.
5. E. Scheirer and M. Slaney, "Construction and evaluation of a robust multifeature speech/music discriminator," Proc. ICASSP, 1997.
6. G. Tzanetakis and P. Cook, "Musical genre classification of audio signals," IEEE Trans. Speech Audio Process., vol. 10, no. 5, 2002.
7. J. Salamon, C. Jacoby and J. P. Bello, "A dataset and taxonomy for urban sound research," Proc. ACM Multimedia, 2014.
8. V. Panayotov, G. Chen, D. Povey and S. Khudanpur, "LibriSpeech: an ASR corpus based on public domain audio books," Proc. ICASSP, 2015.
9. M. Nakagami, "The m-distribution: a general formula of intensity distribution of rapid fading," in Statistical Methods in Radio Wave Propagation, 1960.
10. A. V. Oppenheim and A. S. Willsky, Signals and Systems, 2nd ed., Prentice Hall.
